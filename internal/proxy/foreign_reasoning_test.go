package proxy

import (
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/models"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

const (
	foreignReasoningRequest = `{"model":"gpt-4","stream":true,"input":[` +
		`{"role":"user","content":"hi"},` +
		`{"type":"reasoning","id":"rs_1","summary":[],"encrypted_content":"AAA"},` +
		`{"type":"function_call","id":"fc_1","call_id":"call_1","name":"f","arguments":"{}"},` +
		`{"type":"function_call_output","call_id":"call_1","output":"ok"}]}`
	foreignReasoningRejection = `{"error":{"message":"The encrypted content for item rs_1 could not be verified.","type":"invalid_request_error","param":null,"code":"invalid_encrypted_content"}}`
	responsesCompletedStream  = "event: response.created\ndata: {\"type\":\"response.created\",\"sequence_number\":0,\"response\":{\"id\":\"resp_2\",\"status\":\"in_progress\",\"output\":[]}}\n\n" +
		"event: response.completed\ndata: {\"type\":\"response.completed\",\"sequence_number\":1,\"response\":{\"id\":\"resp_2\",\"status\":\"completed\",\"output\":[],\"usage\":{\"input_tokens\":1,\"output_tokens\":1,\"total_tokens\":2}}}\n\n"
)

type recordingUpstream struct {
	mu     sync.Mutex
	bodies []string
	answer func(body string, w http.ResponseWriter)
}

func (u *recordingUpstream) server(t *testing.T) *httptest.Server {
	return newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		u.mu.Lock()
		u.bodies = append(u.bodies, string(raw))
		u.mu.Unlock()
		u.answer(string(raw), w)
	}))
}

func (u *recordingUpstream) received() []string {
	u.mu.Lock()
	defer u.mu.Unlock()
	return append([]string(nil), u.bodies...)
}

func answerCompleted(_ string, w http.ResponseWriter) {
	w.Header().Set("Content-Type", "text/event-stream")
	w.WriteHeader(http.StatusOK)
	_, _ = io.WriteString(w, responsesCompletedStream)
}

func rejectReasoning(body string, w http.ResponseWriter) {
	if strings.Contains(body, `"reasoning"`) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusBadRequest)
		_, _ = io.WriteString(w, foreignReasoningRejection)
		return
	}
	answerCompleted(body, w)
}

func twoAccountProxy(firstURL, secondURL string, secondPriority int) *Proxy {
	return NewTestProxyBuilder().WithCredentials(
		config.CredentialConfig{
			Name: "primary", Type: config.ProviderTypeOpenAI, BaseURL: firstURL, APIKey: "primary-key",
			Priority: 1, RPM: 100, TPM: 100000,
		},
		config.CredentialConfig{
			Name: "secondary", Type: config.ProviderTypeOpenAI, BaseURL: secondURL, APIKey: "secondary-key",
			Priority: secondPriority, RPM: 100, TPM: 100000,
		},
	).WithMaxProviderRetries(3).Build()
}

func tieredProxy(primaryURL, secondaryURL string) *Proxy {
	return twoAccountProxy(primaryURL, secondaryURL, 3)
}

func assertNoReasoningHistory(t *testing.T, body string) {
	t.Helper()
	assert.NotContains(t, body, `"reasoning"`)
	assert.NotContains(t, body, "encrypted_content")
	assert.NotContains(t, body, "fc_1")
	assert.Contains(t, body, `"call_id":"call_1"`)
}

func TestForeignReasoningRetriesSameCredentialWithoutReasoning(t *testing.T) {
	primary := &recordingUpstream{answer: rejectReasoning}
	primaryServer := primary.server(t)
	defer primaryServer.Close()
	secondary := &recordingUpstream{answer: answerCompleted}
	secondaryServer := secondary.server(t)
	defer secondaryServer.Close()

	prx := tieredProxy(primaryServer.URL, secondaryServer.URL)
	w := httptest.NewRecorder()
	prx.ProxyRequest(w, newRequestHeadersClientRequest("/v1/responses", foreignReasoningRequest))

	require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	assert.Contains(t, w.Body.String(), "response.completed")
	got := primary.received()
	require.Len(t, got, 2)
	assert.Contains(t, got[0], "encrypted_content")
	assertNoReasoningHistory(t, got[1])
	assert.Empty(t, secondary.received())
}

func TestForeignReasoningRejectedTwiceGoesToNextCredential(t *testing.T) {
	primary := &recordingUpstream{answer: func(_ string, w http.ResponseWriter) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusBadRequest)
		_, _ = io.WriteString(w, foreignReasoningRejection)
	}}
	primaryServer := primary.server(t)
	defer primaryServer.Close()
	secondary := &recordingUpstream{answer: answerCompleted}
	secondaryServer := secondary.server(t)
	defer secondaryServer.Close()

	prx := tieredProxy(primaryServer.URL, secondaryServer.URL)
	w := httptest.NewRecorder()
	prx.ProxyRequest(w, newRequestHeadersClientRequest("/v1/responses", foreignReasoningRequest))

	require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	assert.Len(t, primary.received(), 2)
	got := secondary.received()
	require.Len(t, got, 1)
	assertNoReasoningHistory(t, got[0])
}

func TestRetryOnAnotherCredentialKeepsReasoning(t *testing.T) {
	primary := &recordingUpstream{answer: func(_ string, w http.ResponseWriter) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusInternalServerError)
		_, _ = io.WriteString(w, `{"error":{"message":"boom","type":"server_error"}}`)
	}}
	primaryServer := primary.server(t)
	defer primaryServer.Close()
	secondary := &recordingUpstream{answer: answerCompleted}
	secondaryServer := secondary.server(t)
	defer secondaryServer.Close()

	prx := tieredProxy(primaryServer.URL, secondaryServer.URL)
	w := httptest.NewRecorder()
	prx.ProxyRequest(w, newRequestHeadersClientRequest("/v1/responses", foreignReasoningRequest))

	require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	primaryGot := primary.received()
	require.Len(t, primaryGot, 1)
	assert.Contains(t, primaryGot[0], "encrypted_content")
	// Nothing refused the reasoning, so the next account gets it as the client sent it.
	got := secondary.received()
	require.Len(t, got, 1)
	assert.Contains(t, got[0], "encrypted_content")
	assert.Contains(t, got[0], "fc_1")
}

func TestReasoningKeptWhenCredentialServesIt(t *testing.T) {
	primary := &recordingUpstream{answer: answerCompleted}
	primaryServer := primary.server(t)
	defer primaryServer.Close()
	secondary := &recordingUpstream{answer: answerCompleted}
	secondaryServer := secondary.server(t)
	defer secondaryServer.Close()

	prx := tieredProxy(primaryServer.URL, secondaryServer.URL)
	w := httptest.NewRecorder()
	prx.ProxyRequest(w, newRequestHeadersClientRequest("/v1/responses", foreignReasoningRequest))

	require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	got := primary.received()
	require.Len(t, got, 1)
	assert.Contains(t, got[0], "encrypted_content")
	assert.Contains(t, got[0], "fc_1")
}

func TestPlainReasoningKeptOnAnotherCredential(t *testing.T) {
	const request = `{"model":"gpt-4","stream":true,"input":[` +
		`{"role":"user","content":"hi"},` +
		`{"type":"reasoning","id":"rs_1","summary":[{"type":"summary_text","text":"think"}]},` +
		`{"type":"function_call","id":"fc_1","call_id":"call_1","name":"f","arguments":"{}"},` +
		`{"type":"function_call_output","call_id":"call_1","output":"ok"}]}`
	primary := &recordingUpstream{answer: func(_ string, w http.ResponseWriter) {
		w.WriteHeader(http.StatusInternalServerError)
	}}
	primaryServer := primary.server(t)
	defer primaryServer.Close()
	secondary := &recordingUpstream{answer: answerCompleted}
	secondaryServer := secondary.server(t)
	defer secondaryServer.Close()

	prx := tieredProxy(primaryServer.URL, secondaryServer.URL)
	w := httptest.NewRecorder()
	prx.ProxyRequest(w, newRequestHeadersClientRequest("/v1/responses", request))

	require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	got := secondary.received()
	require.Len(t, got, 1)
	assert.Contains(t, got[0], `"think"`)
	assert.Contains(t, got[0], "fc_1")
}

func TestForeignReasoningRetryAmongSameTierPeers(t *testing.T) {
	first := &recordingUpstream{answer: rejectReasoning}
	firstServer := first.server(t)
	defer firstServer.Close()
	second := &recordingUpstream{answer: rejectReasoning}
	secondServer := second.server(t)
	defer secondServer.Close()

	prx := twoAccountProxy(firstServer.URL, secondServer.URL, 1)
	w := httptest.NewRecorder()
	prx.ProxyRequest(w, newRequestHeadersClientRequest("/v1/responses", foreignReasoningRequest))

	require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	got := append(first.received(), second.received()...)
	require.Len(t, got, 2)
	withReasoning := 0
	for _, body := range got {
		if strings.Contains(body, "encrypted_content") {
			withReasoning++
			continue
		}
		assertNoReasoningHistory(t, body)
	}
	assert.Equal(t, 1, withReasoning)
}

func TestDropForeignReasoningOnlyForDirectPassthrough(t *testing.T) {
	direct := &config.CredentialConfig{Name: "a", Type: config.ProviderTypeOpenAI}
	peer := &config.CredentialConfig{Name: "b", Type: config.ProviderTypeProxy}
	cases := []struct {
		name               string
		responses, refused bool
		cred               *config.CredentialConfig
		passthrough, drops bool
	}{
		{"before a refusal", true, false, direct, true, false},
		{"after a refusal", true, true, direct, true, true},
		{"converted request", true, true, direct, false, false},
		{"AIR peer", true, true, peer, true, false},
		{"not a Responses request", false, false, direct, true, false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			r := httptest.NewRequest(http.MethodPost, "/v1/responses", nil)
			if tc.responses {
				r = withReasoningRoute(r)
				reasoningRouteFrom(r.Context()).refused = tc.refused
			}
			req := credentialPreparedRequest{
				body:                 []byte(foreignReasoningRequest),
				proxyBody:            []byte(foreignReasoningRequest),
				passthroughResponses: tc.passthrough,
			}
			req.dropForeignReasoning(r.Context(), tc.cred)
			assert.Equal(t, foreignReasoningRequest, string(req.proxyBody))
			if tc.drops {
				assertNoReasoningHistory(t, string(req.body))
				return
			}
			assert.Equal(t, foreignReasoningRequest, string(req.body))
		})
	}
}

func TestForeignReasoningRefusedInStreamRetriesWithoutReasoning(t *testing.T) {
	for name, event := range map[string]string{
		"error event":          foreignReasoningRejection,
		"response.failed":      `{"type":"response.failed","sequence_number":0,"response":{"id":"resp_1","status":"failed","output":[],"error":{"code":"invalid_encrypted_content","message":"The encrypted content for item rs_1 could not be verified."}}}`,
		"long response.failed": `{"type":"response.failed","sequence_number":0,"response":{"id":"resp_1","status":"failed","output":[],"instructions":"` + strings.Repeat("x", 9000) + `","error":{"code":"invalid_encrypted_content","message":"The encrypted content for item rs_1 could not be verified."}}}`,
	} {
		t.Run(name, func(t *testing.T) {
			only := &recordingUpstream{answer: func(body string, w http.ResponseWriter) {
				if strings.Contains(body, `"reasoning"`) {
					w.Header().Set("Content-Type", "text/event-stream")
					w.WriteHeader(http.StatusOK)
					_, _ = io.WriteString(w, "data: "+event+"\n\n")
					return
				}
				answerCompleted(body, w)
			}}
			server := only.server(t)
			defer server.Close()

			prx := NewTestProxyBuilder().WithCredentials(config.CredentialConfig{
				Name: "only", Type: config.ProviderTypeOpenAI, BaseURL: server.URL, APIKey: "only-key",
				Priority: 1, RPM: 100, TPM: 100000,
			}).WithMaxProviderRetries(3).Build()
			w := httptest.NewRecorder()
			prx.ProxyRequest(w, newRequestHeadersClientRequest("/v1/responses", foreignReasoningRequest))

			require.Equal(t, http.StatusOK, w.Code, w.Body.String())
			assert.Contains(t, w.Body.String(), "response.completed")
			assert.NotContains(t, w.Body.String(), "invalid_encrypted_content")
			bodies := only.received()
			require.Len(t, bodies, 2)
			assert.Contains(t, bodies[0], "encrypted_content")
			assertNoReasoningHistory(t, bodies[1])
		})
	}
}

// A tool call sent with its fc_ id but without its reasoning: OpenAI asks for
// the reasoning it stored with that call, and the request goes once more
// without the ids.
func TestMissingReasoningItemRetriesWithoutIDs(t *testing.T) {
	const request = `{"model":"gpt-4","stream":true,"input":[` +
		`{"role":"user","content":"hi"},` +
		`{"type":"function_call","id":"fc_1","call_id":"call_1","name":"f","arguments":"{}"},` +
		`{"type":"function_call_output","call_id":"call_1","output":"ok"}]}`
	primary := &recordingUpstream{answer: func(body string, w http.ResponseWriter) {
		if strings.Contains(body, `"fc_1"`) {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusBadRequest)
			_, _ = io.WriteString(w, `{"error":{"code":null,"message":"Item 'fc_1' of type 'function_call' was provided without its required 'reasoning' item: 'rs_1'.","param":"input","type":"invalid_request_error"}}`)
			return
		}
		answerCompleted(body, w)
	}}
	primaryServer := primary.server(t)
	defer primaryServer.Close()
	secondary := &recordingUpstream{answer: answerCompleted}
	secondaryServer := secondary.server(t)
	defer secondaryServer.Close()

	prx := tieredProxy(primaryServer.URL, secondaryServer.URL)
	w := httptest.NewRecorder()
	prx.ProxyRequest(w, newRequestHeadersClientRequest("/v1/responses", request))

	require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	got := primary.received()
	require.Len(t, got, 2)
	assert.Contains(t, got[0], `"fc_1"`)
	assert.NotContains(t, got[1], `"fc_1"`)
	assert.Contains(t, got[1], `"call_id":"call_1"`)
	assert.Empty(t, secondary.received())
}

// A reasoning reference stored by another account: the account refuses it,
// and the request goes once more without the reasoning and the ids tied to it.
func TestReasoningReferenceFromAnotherAccountRetriesWithoutIt(t *testing.T) {
	const request = `{"model":"gpt-4","stream":true,"input":[` +
		`{"role":"user","content":"hi"},` +
		`{"type":"reasoning","id":"rs_1"},` +
		`{"type":"function_call","id":"fc_1","call_id":"call_1","name":"f","arguments":"{}"},` +
		`{"type":"function_call_output","call_id":"call_1","output":"ok"}]}`
	for name, refusal := range map[string]string{
		"not found":           `{"error":{"code":null,"message":"Item with id 'rs_1' not found.","param":"input","type":"invalid_request_error"}}`,
		"tool call not found": `{"error":{"code":null,"message":"Item with id 'fc_1' not found.","param":"input","type":"invalid_request_error"}}`,
		"another resource":    `{"error":{"code":null,"message":"The requested item was created under a different Azure OpenAI resource. Use the same resource that created the item to access it.","param":null,"type":"invalid_request_error"}}`,
	} {
		t.Run(name, func(t *testing.T) {
			primary := &recordingUpstream{answer: func(body string, w http.ResponseWriter) {
				if strings.Contains(body, `"rs_1"`) {
					w.Header().Set("Content-Type", "application/json")
					w.WriteHeader(http.StatusBadRequest)
					_, _ = io.WriteString(w, refusal)
					return
				}
				answerCompleted(body, w)
			}}
			primaryServer := primary.server(t)
			defer primaryServer.Close()
			secondary := &recordingUpstream{answer: answerCompleted}
			secondaryServer := secondary.server(t)
			defer secondaryServer.Close()

			prx := tieredProxy(primaryServer.URL, secondaryServer.URL)
			w := httptest.NewRecorder()
			prx.ProxyRequest(w, newRequestHeadersClientRequest("/v1/responses", request))

			require.Equal(t, http.StatusOK, w.Code, w.Body.String())
			got := primary.received()
			require.Len(t, got, 2)
			assert.Contains(t, got[0], `"rs_1"`)
			assertNoReasoningHistory(t, got[1])
			assert.Empty(t, secondary.received())
		})
	}
}

// A Chat request to a responses_only model carries its reasoning back in
// thinking_blocks; another account refuses it, and the request goes once more
// without it.
func TestResponsesOnlyChatReasoningFromAnotherAccountRetriesWithoutIt(t *testing.T) {
	for _, stream := range []bool{false, true} {
		t.Run(map[bool]string{false: "plain", true: "stream"}[stream], func(t *testing.T) {
			testResponsesOnlyChatReasoningRetry(t, stream)
		})
	}
}

func testResponsesOnlyChatReasoningRetry(t *testing.T, stream bool) {
	request := `{"model":"gpt-5-pro","stream":` + map[bool]string{false: "false", true: "true"}[stream] + `,"messages":[` +
		`{"role":"user","content":"hi"},` +
		`{"role":"assistant","content":"","thinking_blocks":[{"type":"responses_reasoning","id":"rs_1","encrypted_content":"AAA","summary":[]}],` +
		`"tool_calls":[{"id":"call_1","type":"function","function":{"name":"f","arguments":"{}"}}]},` +
		`{"role":"tool","tool_call_id":"call_1","content":"ok"}]}`
	upstream := &recordingUpstream{answer: func(body string, w http.ResponseWriter) {
		w.Header().Set("Content-Type", "application/json")
		if strings.Contains(body, `"rs_1"`) {
			w.WriteHeader(http.StatusBadRequest)
			_, _ = io.WriteString(w, `{"error":{"code":null,"message":"The requested item was created under a different Azure OpenAI resource. Use the same resource that created the item to access it.","param":null,"type":"invalid_request_error"}}`)
			return
		}
		completed := `{"id":"resp_2","object":"response","created_at":1700000000,"model":"gpt-5-pro","status":"completed",` +
			`"output":[{"type":"message","id":"msg_2","status":"completed","role":"assistant","content":[{"type":"output_text","text":"done","annotations":[]}]}],` +
			`"usage":{"input_tokens":1,"output_tokens":1,"total_tokens":2}}`
		if !stream {
			_, _ = io.WriteString(w, completed)
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"sequence_number\":1,\"output_index\":0,\"content_index\":0,\"delta\":\"done\"}\n\n"+
			"event: response.completed\ndata: {\"type\":\"response.completed\",\"sequence_number\":2,\"response\":"+completed+"}\n\n")
	}}
	server := upstream.server(t)
	defer server.Close()

	cred := config.CredentialConfig{Name: "openai_main", Type: config.ProviderTypeOpenAI, BaseURL: server.URL, APIKey: "k", RPM: -1, TPM: -1}
	prx := NewTestProxyBuilder().WithCredentials(cred).WithMasterKey("master-key").WithMaxProviderRetries(3).Build()
	prx.modelManager = models.New(prx.logger, 50, []config.ModelRPMConfig{
		{Name: "gpt-5-pro", ResponsesOnly: true, Credential: cred.Name, RPM: -1, TPM: -1},
	})
	prx.modelManager.LoadModelsFromConfig([]config.CredentialConfig{cred})
	w := httptest.NewRecorder()
	prx.ProxyRequest(w, newRequestHeadersClientRequest("/v1/chat/completions", request))

	require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	assert.Contains(t, w.Body.String(), "done")
	got := upstream.received()
	require.Len(t, got, 2)
	assert.Contains(t, got[0], `"rs_1"`)
	assert.NotContains(t, got[1], `"rs_1"`)
	assert.NotContains(t, got[1], `"encrypted_content":`)
	assert.Contains(t, got[1], `"call_id":"call_1"`)
}

// A request that does not go upstream as Responses has no reasoning to drop:
// the same refusal is not retried, since the request would go again unchanged.
func TestPlainChatReasoningRefusalIsNotRetried(t *testing.T) {
	upstream := &recordingUpstream{answer: func(_ string, w http.ResponseWriter) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusBadRequest)
		_, _ = io.WriteString(w, `{"error":{"code":null,"message":"Item with id 'rs_1' not found.","param":"input","type":"invalid_request_error"}}`)
	}}
	server := upstream.server(t)
	defer server.Close()

	cred := config.CredentialConfig{Name: "openai_main", Type: config.ProviderTypeOpenAI, BaseURL: server.URL, APIKey: "k", RPM: -1, TPM: -1}
	prx := NewTestProxyBuilder().WithCredentials(cred).WithMasterKey("master-key").WithMaxProviderRetries(3).Build()
	w := httptest.NewRecorder()
	prx.ProxyRequest(w, newRequestHeadersClientRequest("/v1/chat/completions", `{"model":"gpt-4","messages":[{"role":"user","content":"hi"}]}`))

	assert.Equal(t, http.StatusBadRequest, w.Code, w.Body.String())
	assert.Len(t, upstream.received(), 1)
}
