package main

import (
	"bufio"
	"context"
	"errors"
	"flag"
	"fmt"
	"net/http"
	"net/url"
	"os"
	"strings"
	"time"

	"ollama-test/internal/ollama"

	"github.com/charmbracelet/bubbles/list"
	"github.com/charmbracelet/bubbles/spinner"
	"github.com/charmbracelet/bubbles/textinput"
	"github.com/charmbracelet/bubbles/viewport"
	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"
)

type screen int

const (
	screenLoading screen = iota
	screenPicking
	screenChat
	screenWaiting
	screenError
)

type appModel struct {
	client *ollama.Client

	state    screen
	models   []ollama.Model
	selected string
	history  []ollama.Message
	err      error

	lastMetrics         responseMetrics
	sessionPromptTokens int
	sessionOutputTokens int
	streamCancel        context.CancelFunc
	streamingIndex      int

	list     list.Model
	input    textinput.Model
	viewport viewport.Model
	spinner  spinner.Model

	width  int
	height int
}

type modelItem struct {
	name        string
	description string
}

func (i modelItem) Title() string       { return i.name }
func (i modelItem) Description() string { return i.description }
func (i modelItem) FilterValue() string { return i.name }

type modelsLoadedMsg []ollama.Model

type chatStreamStartedMsg struct {
	stream <-chan chatStreamEvent
	cancel context.CancelFunc
}

type chatStreamEventMsg struct {
	stream <-chan chatStreamEvent
	event  chatStreamEvent
}

type chatStreamClosedMsg struct{}

type chatStreamEvent struct {
	response ollama.ChatResponse
	err      error
}

type errMsg struct {
	err error
}

type responseMetrics struct {
	promptTokens    int
	outputTokens    int
	tokensPerSecond float64
	rateBasis       string
	totalDuration   time.Duration
	loadDuration    time.Duration
	promptDuration  time.Duration
	evalDuration    time.Duration
}

func (m responseMetrics) totalTokens() int {
	return m.promptTokens + m.outputTokens
}

func (m responseMetrics) available() bool {
	return m.promptTokens > 0 || m.outputTokens > 0 || m.totalDuration > 0 || m.evalDuration > 0
}

var (
	titleStyle     = lipgloss.NewStyle().Bold(true).Foreground(lipgloss.Color("39"))
	errorStyle     = lipgloss.NewStyle().Foreground(lipgloss.Color("196"))
	statusStyle    = lipgloss.NewStyle().Foreground(lipgloss.Color("244"))
	userStyle      = lipgloss.NewStyle().Bold(true).Foreground(lipgloss.Color("214"))
	assistantStyle = lipgloss.NewStyle().Bold(true).Foreground(lipgloss.Color("42"))
)

func main() {
	baseURL := flag.String("base-url", env("OLLAMA_BASE_URL", ollama.DefaultBaseURL), "ollama api base url")
	flag.Parse()

	apiKey := env("OLLAMA_API_KEY", "")
	client, err := ollama.NewClient(*baseURL, apiKey, &http.Client{Timeout: 2 * time.Minute})
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}

	app := newApp(client)
	if needsAPIKey(*baseURL) && strings.TrimSpace(apiKey) == "" {
		app.state = screenError
		app.err = errors.New("OLLAMA_API_KEY is required for ollama.com cloud api access")
	}

	if _, err := tea.NewProgram(app, tea.WithAltScreen()).Run(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

func newApp(client *ollama.Client) appModel {
	modelList := list.New(nil, list.NewDefaultDelegate(), 0, 0)
	modelList.Title = "models"
	modelList.SetShowStatusBar(false)
	modelList.SetFilteringEnabled(true)
	modelList.DisableQuitKeybindings()

	input := textinput.New()
	input.Placeholder = "ask something"
	input.Prompt = "> "
	input.Focus()

	spin := spinner.New()
	spin.Spinner = spinner.Dot

	return appModel{
		client:         client,
		state:          screenLoading,
		list:           modelList,
		input:          input,
		viewport:       viewport.New(0, 0),
		spinner:        spin,
		streamingIndex: -1,
	}
}

func (m appModel) Init() tea.Cmd {
	if m.state == screenError {
		return nil
	}
	return tea.Batch(m.spinner.Tick, loadModelsCmd(m.client))
}

func (m appModel) Update(msg tea.Msg) (tea.Model, tea.Cmd) {
	var cmds []tea.Cmd

	switch msg := msg.(type) {
	case tea.WindowSizeMsg:
		m.resize(msg.Width, msg.Height)
	case spinner.TickMsg:
		var cmd tea.Cmd
		m.spinner, cmd = m.spinner.Update(msg)
		cmds = append(cmds, cmd)
	case modelsLoadedMsg:
		m.models = []ollama.Model(msg)
		if len(m.models) == 0 {
			m.state = screenError
			m.err = errors.New("no models returned by ollama")
			return m, nil
		}
		m.list.SetItems(modelItems(m.models))
		m.state = screenPicking
	case chatStreamStartedMsg:
		m.streamCancel = msg.cancel
		return m, waitForStreamCmd(msg.stream)
	case chatStreamEventMsg:
		if msg.event.err != nil {
			m.stopStream()
			m.state = screenError
			m.err = msg.event.err
			return m, nil
		}
		m.appendStreamChunk(msg.event.response)
		if msg.event.response.Done {
			m.stopStream()
			m.applyMetrics(&msg.event.response)
			m.state = screenChat
			m.input.SetValue("")
			m.input.Focus()
			m.refreshViewport()
			return m, nil
		}
		m.refreshViewport()
		return m, waitForStreamCmd(msg.stream)
	case chatStreamClosedMsg:
		m.stopStream()
		if m.state == screenWaiting {
			m.state = screenChat
			m.input.SetValue("")
			m.input.Focus()
			m.refreshViewport()
		}
	case errMsg:
		m.state = screenError
		m.err = msg.err
	case tea.KeyMsg:
		switch msg.String() {
		case "ctrl+c":
			m.stopStream()
			return m, tea.Quit
		case "q":
			if m.state == screenLoading || m.state == screenError || m.state == screenWaiting || (m.state == screenPicking && !m.list.SettingFilter()) {
				m.stopStream()
				return m, tea.Quit
			}
		case "r":
			if m.state == screenError {
				m.state = screenLoading
				m.err = nil
				return m, tea.Batch(m.spinner.Tick, loadModelsCmd(m.client))
			}
		}
	}

	switch m.state {
	case screenPicking:
		return m.updatePicking(msg, cmds)
	case screenChat:
		return m.updateChat(msg, cmds)
	case screenWaiting:
		return m, tea.Batch(cmds...)
	default:
		return m, tea.Batch(cmds...)
	}
}

func (m appModel) updatePicking(msg tea.Msg, cmds []tea.Cmd) (tea.Model, tea.Cmd) {
	if key, ok := msg.(tea.KeyMsg); ok && key.String() == "enter" {
		item, ok := m.list.SelectedItem().(modelItem)
		if !ok {
			return m, nil
		}
		m.selected = item.name
		m.state = screenChat
		m.input.Focus()
		m.refreshViewport()
		return m, nil
	}

	var cmd tea.Cmd
	m.list, cmd = m.list.Update(msg)
	cmds = append(cmds, cmd)
	return m, tea.Batch(cmds...)
}

func (m appModel) updateChat(msg tea.Msg, cmds []tea.Cmd) (tea.Model, tea.Cmd) {
	if key, ok := msg.(tea.KeyMsg); ok {
		switch key.String() {
		case "enter":
			prompt := strings.TrimSpace(m.input.Value())
			if prompt == "" {
				return m, nil
			}
			userMessage := ollama.Message{Role: "user", Content: prompt}
			m.history = append(m.history, userMessage)
			m.history = append(m.history, ollama.Message{Role: "assistant"})
			m.streamingIndex = len(m.history) - 1
			m.state = screenWaiting
			m.input.Blur()
			m.refreshViewport()
			return m, startChatStreamCmd(m.client, m.selected, m.history[:m.streamingIndex])
		case "ctrl+p":
			m.state = screenPicking
			return m, nil
		}
	}

	var inputCmd tea.Cmd
	m.input, inputCmd = m.input.Update(msg)
	cmds = append(cmds, inputCmd)

	var viewportCmd tea.Cmd
	m.viewport, viewportCmd = m.viewport.Update(msg)
	cmds = append(cmds, viewportCmd)
	return m, tea.Batch(cmds...)
}

func (m appModel) View() string {
	header := titleStyle.Render("ollama cloud tui")
	switch m.state {
	case screenLoading:
		return header + "\n\n" + m.spinner.View() + " loading models\n\n" + statusStyle.Render("q: quit")
	case screenPicking:
		return header + "\n\n" + m.list.View() + "\n" + statusStyle.Render("enter: select  /: filter  q: quit")
	case screenChat, screenWaiting:
		modelLine := statusStyle.Render("model: " + m.selected)
		if metrics := m.metricsView(); metrics != "" {
			modelLine += "\n" + metrics
		}
		footer := statusStyle.Render("enter: send  ctrl+p: models  ctrl+c: quit")
		if m.state == screenWaiting {
			footer = m.spinner.View() + " streaming from " + m.selected + "\n" + statusStyle.Render("q: quit")
		}
		return header + "\n" + modelLine + "\n\n" + m.viewport.View() + "\n\n" + m.input.View() + "\n" + footer
	case screenError:
		message := "unknown error"
		if m.err != nil {
			message = m.err.Error()
		}
		return header + "\n\n" + errorStyle.Render(message) + "\n\n" + statusStyle.Render("r: retry  q: quit")
	default:
		return ""
	}
}

func (m *appModel) resize(width, height int) {
	m.width = width
	m.height = height
	contentWidth := max(20, width-4)

	m.list.SetSize(contentWidth, max(8, height-6))
	m.viewport.Width = contentWidth
	m.viewport.Height = max(5, height-13)
	m.input.Width = contentWidth
	m.refreshViewport()
}

func (m *appModel) refreshViewport() {
	if m.viewport.Width == 0 {
		return
	}
	if len(m.history) == 0 {
		m.viewport.SetContent(statusStyle.Render("choose a model, then send a prompt."))
		return
	}

	var b strings.Builder
	bodyStyle := lipgloss.NewStyle().Width(m.viewport.Width)
	for i, message := range m.history {
		if i > 0 {
			b.WriteString("\n\n")
		}
		switch message.Role {
		case "user":
			b.WriteString(userStyle.Render("you"))
		default:
			b.WriteString(assistantStyle.Render("assistant"))
		}
		b.WriteString("\n")
		b.WriteString(bodyStyle.Render(message.Content))
	}
	m.viewport.SetContent(b.String())
	m.viewport.GotoBottom()
}

func (m *appModel) appendStreamChunk(chunk ollama.ChatResponse) {
	if m.streamingIndex < 0 || m.streamingIndex >= len(m.history) {
		return
	}
	if chunk.Message.Role != "" {
		m.history[m.streamingIndex].Role = chunk.Message.Role
	}
	m.history[m.streamingIndex].Content += chunk.Message.Content
}

func (m *appModel) applyMetrics(resp *ollama.ChatResponse) {
	metrics := responseMetrics{
		promptTokens:   resp.PromptEvalCount,
		outputTokens:   resp.EvalCount,
		totalDuration:  time.Duration(resp.TotalDuration),
		loadDuration:   time.Duration(resp.LoadDuration),
		promptDuration: time.Duration(resp.PromptEvalDuration),
		evalDuration:   time.Duration(resp.EvalDuration),
	}
	switch {
	case metrics.evalDuration > 0:
		metrics.tokensPerSecond = float64(metrics.outputTokens) / metrics.evalDuration.Seconds()
		metrics.rateBasis = "gen"
	case metrics.totalDuration > 0:
		metrics.tokensPerSecond = float64(metrics.outputTokens) / metrics.totalDuration.Seconds()
		metrics.rateBasis = "total"
	}

	m.lastMetrics = metrics
	m.sessionPromptTokens += metrics.promptTokens
	m.sessionOutputTokens += metrics.outputTokens
	m.streamingIndex = -1
}

func (m *appModel) stopStream() {
	if m.streamCancel != nil {
		m.streamCancel()
		m.streamCancel = nil
	}
	m.streamingIndex = -1
}

func (m appModel) metricsView() string {
	if !m.lastMetrics.available() {
		return ""
	}

	speed := "last: n/a tok/s"
	if m.lastMetrics.tokensPerSecond > 0 {
		speed = fmt.Sprintf("last: %.1f tok/s (%s)", m.lastMetrics.tokensPerSecond, m.lastMetrics.rateBasis)
	}
	tokens := fmt.Sprintf(
		"tokens: input %d  output %d  total %d",
		m.lastMetrics.promptTokens,
		m.lastMetrics.outputTokens,
		m.lastMetrics.totalTokens(),
	)
	timing := "time: " + strings.Join(m.lastMetrics.timingParts(), "  ")
	sessionTotal := m.sessionPromptTokens + m.sessionOutputTokens
	session := fmt.Sprintf(
		"session: input %d  output %d  total %d",
		m.sessionPromptTokens,
		m.sessionOutputTokens,
		sessionTotal,
	)
	return statusStyle.Render(strings.Join([]string{speed, tokens, timing, session}, "\n"))
}

func (m responseMetrics) timingParts() []string {
	parts := make([]string, 0, 4)
	if m.loadDuration > 0 {
		parts = append(parts, "load "+formatDuration(m.loadDuration))
	}
	if m.promptDuration > 0 {
		parts = append(parts, "prompt "+formatDuration(m.promptDuration))
	}
	if m.evalDuration > 0 {
		parts = append(parts, "gen "+formatDuration(m.evalDuration))
	}
	if m.totalDuration > 0 {
		parts = append(parts, "total "+formatDuration(m.totalDuration))
	}
	if len(parts) == 0 {
		return []string{"unavailable"}
	}
	return parts
}

func modelItems(models []ollama.Model) []list.Item {
	items := make([]list.Item, 0, len(models))
	for _, model := range models {
		name := model.DisplayName()
		if name == "" {
			continue
		}
		items = append(items, modelItem{
			name:        name,
			description: modelDescription(model),
		})
	}
	return items
}

func modelDescription(model ollama.Model) string {
	parts := make([]string, 0, 3)
	if model.Details.ParameterSize != "" {
		parts = append(parts, model.Details.ParameterSize)
	}
	if model.Details.Family != "" {
		parts = append(parts, model.Details.Family)
	}
	if model.Details.QuantizationLevel != "" {
		parts = append(parts, model.Details.QuantizationLevel)
	}
	if len(parts) == 0 {
		return "available"
	}
	return strings.Join(parts, " / ")
}

func loadModelsCmd(client *ollama.Client) tea.Cmd {
	return func() tea.Msg {
		ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
		defer cancel()

		models, err := client.ListModels(ctx)
		if err != nil {
			return errMsg{err: err}
		}
		return modelsLoadedMsg(models)
	}
}

func startChatStreamCmd(client *ollama.Client, model string, history []ollama.Message) tea.Cmd {
	messages := append([]ollama.Message(nil), history...)
	return func() tea.Msg {
		ctx, cancel := context.WithCancel(context.Background())
		stream := make(chan chatStreamEvent, 16)
		go func() {
			defer close(stream)
			err := client.ChatStream(ctx, model, messages, func(response ollama.ChatResponse) error {
				select {
				case stream <- chatStreamEvent{response: response}:
					return nil
				case <-ctx.Done():
					return ctx.Err()
				}
			})
			if err != nil && !errors.Is(err, context.Canceled) {
				stream <- chatStreamEvent{err: err}
			}
		}()
		return chatStreamStartedMsg{
			stream: stream,
			cancel: cancel,
		}
	}
}

func waitForStreamCmd(stream <-chan chatStreamEvent) tea.Cmd {
	return func() tea.Msg {
		event, ok := <-stream
		if !ok {
			return chatStreamClosedMsg{}
		}
		return chatStreamEventMsg{
			stream: stream,
			event:  event,
		}
	}
}

func env(key, fallback string) string {
	value := strings.TrimSpace(os.Getenv(key))
	if value == "" {
		value = dotEnv(key)
	}
	if value == "" {
		return fallback
	}
	return value
}

func dotEnv(key string) string {
	file, err := os.Open(".env")
	if err != nil {
		return ""
	}
	defer file.Close()

	scanner := bufio.NewScanner(file)
	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		name, value, ok := strings.Cut(line, "=")
		if !ok || strings.TrimSpace(name) != key {
			continue
		}
		return strings.Trim(strings.TrimSpace(value), `"'`)
	}
	return ""
}

func formatDuration(d time.Duration) string {
	if d <= 0 {
		return "0s"
	}
	if d < time.Second {
		return d.Round(time.Millisecond).String()
	}
	return d.Round(10 * time.Millisecond).String()
}

func needsAPIKey(rawURL string) bool {
	parsed, err := url.Parse(rawURL)
	if err != nil {
		return false
	}
	return strings.EqualFold(parsed.Hostname(), "ollama.com")
}

func max(a, b int) int {
	if a > b {
		return a
	}
	return b
}
