package proxy

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"sync"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/models"
)

// The live checks in this file run the router against DeepSeek's own API, with
// a recording relay in between, to see what the router sends for a tool loop
// that carries no reasoning_content:
//
//	AIR_DEEPSEEK_LIVE=1 DEEPSEEK_API_KEY=sk-... \
//	go test ./internal/proxy/ -run TestDeepSeekLiveReasoningContent -v
//
// What DeepSeek does (checked by hand on deepseek-flash and deepseek-v4-pro):
// a tool call it generated itself on this account goes through without
// reasoning_content; a tool call it does not know (another account, another
// provider, a client that made it up) is refused with 400 unless
// reasoning_content is a string, "" included.

const deepSeekLiveModel = "deepseek-flash"

// liveUpstreamCall is one request the router sent to DeepSeek and the status it got.
type liveUpstreamCall struct {
	body   string
	status int
}

// deepSeekLiveRelay forwards every request to DeepSeek and records it.
type deepSeekLiveRelay struct {
	mu    sync.Mutex
	calls []liveUpstreamCall
}

func (d *deepSeekLiveRelay) server(t *testing.T, baseURL string) *httptest.Server {
	return newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		out, err := http.NewRequestWithContext(r.Context(), r.Method, baseURL+r.URL.Path, bytes.NewReader(body))
		if err != nil {
			http.Error(w, err.Error(), http.StatusBadGateway)
			return
		}
		out.Header = r.Header.Clone()
		resp, err := http.DefaultClient.Do(out)
		if err != nil {
			http.Error(w, err.Error(), http.StatusBadGateway)
			return
		}
		defer resp.Body.Close()
		d.mu.Lock()
		d.calls = append(d.calls, liveUpstreamCall{body: string(body), status: resp.StatusCode})
		d.mu.Unlock()
		for k, v := range resp.Header {
			w.Header()[k] = v
		}
		w.WriteHeader(resp.StatusCode)
		_, _ = io.Copy(w, resp.Body)
	}))
}

func (d *deepSeekLiveRelay) taken() []liveUpstreamCall {
	d.mu.Lock()
	defer d.mu.Unlock()
	calls := d.calls
	d.calls = nil
	return calls
}

// deepSeekLiveReasoningProxy builds a router whose one credential reaches the
// real DeepSeek through the relay, or skips the test.
func deepSeekLiveReasoningProxy(t *testing.T) (*Proxy, *deepSeekLiveRelay) {
	t.Helper()
	if os.Getenv("AIR_DEEPSEEK_LIVE") != "1" {
		t.Skip("AIR_DEEPSEEK_LIVE is not enabled")
	}
	key := os.Getenv("DEEPSEEK_API_KEY")
	if key == "" {
		t.Skip("DEEPSEEK_API_KEY is not set")
	}
	baseURL := os.Getenv("DEEPSEEK_BASE_URL")
	if baseURL == "" {
		baseURL = "https://api.deepseek.com"
	}
	relay := &deepSeekLiveRelay{}
	server := relay.server(t, strings.TrimSuffix(baseURL, "/"))
	t.Cleanup(server.Close)

	cred := config.CredentialConfig{
		Name: "deepseek-live", Type: config.ProviderTypeOpenAI, BaseURL: server.URL, APIKey: key,
		RPM: 60, TPM: 1000000,
	}
	prx := NewTestProxyBuilder().WithCredentials(cred).WithMasterKey("master-key").Build()
	noPassthrough := false
	prx.modelManager = models.New(prx.logger, 50, []config.ModelRPMConfig{{
		Name: deepSeekLiveModel, Model: deepSeekLiveModel, Credential: cred.Name, PassthroughResponses: &noPassthrough,
	}})
	prx.modelManager.LoadModelsFromConfig([]config.CredentialConfig{cred})
	return prx, relay
}

func deepSeekLiveRequest(t *testing.T, prx *Proxy, path, body string) *httptest.ResponseRecorder {
	t.Helper()
	req := httptest.NewRequest(http.MethodPost, path, strings.NewReader(body))
	req.Header.Set("Authorization", "Bearer master-key")
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()
	prx.ProxyRequest(w, req)
	return w
}

const deepSeekLiveTools = `[{"type":"function","function":{"name":"get_weather","description":"Get the weather for a city","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]`

// TestDeepSeekLiveReasoningContentOwnLoopSentAsIs: DeepSeek starts the tool
// loop itself, the client sends it back without reasoning_content, and the
// router forwards it as it is, in one request.
func TestDeepSeekLiveReasoningContentOwnLoopSentAsIs(t *testing.T) {
	prx, relay := deepSeekLiveReasoningProxy(t)
	user := `{"role":"user","content":"What is the weather in Paris? Use the tool."}`

	w := deepSeekLiveRequest(t, prx, "/v1/chat/completions",
		`{"model":"`+deepSeekLiveModel+`","reasoning_effort":"high","messages":[`+user+`],"tools":`+deepSeekLiveTools+`}`)
	require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	relay.taken()
	var first struct {
		Choices []struct {
			Message struct {
				ToolCalls        []json.RawMessage `json:"tool_calls"`
				ReasoningContent string            `json:"reasoning_content"`
			} `json:"message"`
		} `json:"choices"`
	}
	require.NoError(t, json.Unmarshal(w.Body.Bytes(), &first))
	require.NotEmpty(t, first.Choices)
	calls := first.Choices[0].Message.ToolCalls
	require.NotEmpty(t, calls, "DeepSeek did not call the tool: %s", w.Body.String())
	var call struct {
		ID string `json:"id"`
	}
	require.NoError(t, json.Unmarshal(calls[0], &call))
	t.Logf("DeepSeek reasoned %d characters before the tool call", len(first.Choices[0].Message.ReasoningContent))

	toolCalls, _ := json.Marshal(calls)
	w = deepSeekLiveRequest(t, prx, "/v1/chat/completions",
		`{"model":"`+deepSeekLiveModel+`","reasoning_effort":"high","messages":[`+user+`,`+
			`{"role":"assistant","content":"","tool_calls":`+string(toolCalls)+`},`+
			`{"role":"tool","tool_call_id":"`+call.ID+`","content":"sunny, 21C"}],"tools":`+deepSeekLiveTools+`}`)
	require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	assert.Contains(t, w.Body.String(), "21")
	sent := relay.taken()
	require.Len(t, sent, 1, "the router must not resend a loop DeepSeek accepted")
	assert.NotContains(t, sent[0].body, "reasoning_content")
	assert.Equal(t, http.StatusOK, sent[0].status)
}

// TestDeepSeekLiveReasoningContentForeignLoopFilledAfterRefusal: the tool loop
// was not made by DeepSeek on this account, so DeepSeek refuses it; the router
// sends it once more with reasoning_content "" and the client gets the answer.
// The same on every endpoint that reaches DeepSeek as Chat Completions.
func TestDeepSeekLiveReasoningContentForeignLoopFilledAfterRefusal(t *testing.T) {
	prx, relay := deepSeekLiveReasoningProxy(t)
	cases := []struct {
		name, path, body string
	}{
		{"chat", "/v1/chat/completions", `{"model":"` + deepSeekLiveModel + `","messages":[` +
			`{"role":"user","content":"What is the weather in Paris? Use the tool."},` +
			`{"role":"assistant","content":"","tool_calls":[{"id":"call_foreign_1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}}]},` +
			`{"role":"tool","tool_call_id":"call_foreign_1","content":"sunny, 21C"}],"tools":` + deepSeekLiveTools + `}`},
		{"chat stream", "/v1/chat/completions", `{"model":"` + deepSeekLiveModel + `","stream":true,"messages":[` +
			`{"role":"user","content":"What is the weather in Paris? Use the tool."},` +
			`{"role":"assistant","content":"","tool_calls":[{"id":"call_foreign_1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}}]},` +
			`{"role":"tool","tool_call_id":"call_foreign_1","content":"sunny, 21C"}],"tools":` + deepSeekLiveTools + `}`},
		{"messages", "/v1/messages", `{"model":"` + deepSeekLiveModel + `","max_tokens":512,"messages":[` +
			`{"role":"user","content":"What is the weather in Paris? Use the tool."},` +
			`{"role":"assistant","content":[{"type":"tool_use","id":"call_foreign_1","name":"get_weather","input":{"city":"Paris"}}]},` +
			`{"role":"user","content":[{"type":"tool_result","tool_use_id":"call_foreign_1","content":"sunny, 21C"}]}],` +
			`"tools":[{"name":"get_weather","description":"Get the weather for a city","input_schema":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}]}`},
		{"responses", "/v1/responses", `{"model":"` + deepSeekLiveModel + `","input":[` +
			`{"role":"user","content":"What is the weather in Paris? Use the tool."},` +
			`{"type":"function_call","call_id":"call_foreign_1","name":"get_weather","arguments":"{\"city\":\"Paris\"}"},` +
			`{"type":"function_call_output","call_id":"call_foreign_1","output":"sunny, 21C"}],` +
			`"tools":[{"type":"function","name":"get_weather","description":"Get the weather for a city","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}]}`},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			w := deepSeekLiveRequest(t, prx, tc.path, tc.body)
			require.Equal(t, http.StatusOK, w.Code, w.Body.String())
			assert.Contains(t, w.Body.String(), "21")
			sent := relay.taken()
			require.Len(t, sent, 2)
			assert.NotContains(t, sent[0].body, "reasoning_content")
			assert.Equal(t, http.StatusBadRequest, sent[0].status)
			assert.Contains(t, sent[1].body, `"reasoning_content":""`)
			assert.Equal(t, http.StatusOK, sent[1].status)
		})
	}
}
