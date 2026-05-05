package ollama

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"
)

func TestListModels(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet {
			t.Fatalf("method = %s, want GET", r.Method)
		}
		if r.URL.Path != "/api/tags" {
			t.Fatalf("path = %s, want /api/tags", r.URL.Path)
		}
		if got := r.Header.Get("Authorization"); got != "Bearer test-key" {
			t.Fatalf("authorization = %q, want bearer token", got)
		}
		_ = json.NewEncoder(w).Encode(map[string]any{
			"models": []map[string]any{
				{"name": "qwen3:8b", "model": "qwen3:8b"},
				{"name": "gemma3", "model": "gemma3"},
			},
		})
	}))
	defer server.Close()

	client, err := NewClient(server.URL+"/api", "test-key", server.Client())
	if err != nil {
		t.Fatal(err)
	}

	models, err := client.ListModels(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if len(models) != 2 {
		t.Fatalf("len(models) = %d, want 2", len(models))
	}
	if models[0].DisplayName() != "gemma3" {
		t.Fatalf("models were not sorted by display name: %#v", models)
	}
}

func TestChatStreamReadsChunks(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			t.Fatalf("method = %s, want POST", r.Method)
		}
		if r.URL.Path != "/api/chat" {
			t.Fatalf("path = %s, want /api/chat", r.URL.Path)
		}

		var body struct {
			Model    string    `json:"model"`
			Messages []Message `json:"messages"`
			Stream   bool      `json:"stream"`
		}
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Fatal(err)
		}
		if !body.Stream {
			t.Fatal("stream = false, want true")
		}

		w.Header().Set("Content-Type", "application/x-ndjson")
		encoder := json.NewEncoder(w)
		_ = encoder.Encode(ChatResponse{
			Model: "gemma3",
			Message: Message{
				Role:    "assistant",
				Content: "he",
			},
		})
		_ = encoder.Encode(ChatResponse{
			Model: "gemma3",
			Message: Message{
				Role:    "assistant",
				Content: "llo",
			},
			Done:               true,
			PromptEvalCount:    3,
			PromptEvalDuration: 100_000_000,
			EvalCount:          5,
			EvalDuration:       1_000_000_000,
			TotalDuration:      1_200_000_000,
		})
	}))
	defer server.Close()

	client, err := NewClient(server.URL+"/api", "", server.Client())
	if err != nil {
		t.Fatal(err)
	}

	var got []ChatResponse
	err = client.ChatStream(context.Background(), "gemma3", []Message{{Role: "user", Content: "hello"}}, func(chunk ChatResponse) error {
		got = append(got, chunk)
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 2 {
		t.Fatalf("chunks = %d, want 2", len(got))
	}
	if got[0].Message.Content+got[1].Message.Content != "hello" {
		t.Fatalf("content = %q, want hello", got[0].Message.Content+got[1].Message.Content)
	}
	if got[1].PromptEvalCount != 3 || got[1].EvalCount != 5 {
		t.Fatalf("metrics = %d/%d, want 3/5", got[1].PromptEvalCount, got[1].EvalCount)
	}
}
