package main

import (
	"strings"
	"testing"
	"time"

	"ollama-test/internal/ollama"
)

func TestMetricsFallsBackToTotalDuration(t *testing.T) {
	var model appModel
	model.applyMetrics(&ollama.ChatResponse{
		PromptEvalCount: 12,
		EvalCount:       23,
		TotalDuration:   int64(734 * time.Millisecond),
	})

	view := model.metricsView()
	if !strings.Contains(view, "31.3 tok/s (total)") {
		t.Fatalf("metrics view = %q, want total-duration token rate", view)
	}
	if !strings.Contains(view, "time: total 734ms") {
		t.Fatalf("metrics view = %q, want total timing only", view)
	}
	if strings.Contains(view, "gen 0s") || strings.Contains(view, "load 0s") || strings.Contains(view, "prompt 0s") {
		t.Fatalf("metrics view includes zero timing fields: %q", view)
	}
}
