package proxy

import (
	"bytes"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestResendWithReasoningContent(t *testing.T) {
	const loop = `{"messages":[{"role":"user","content":"hi"},{"role":"assistant","tool_calls":[{"id":"c1"}]},{"role":"tool","tool_call_id":"c1","content":"ok"}]}`
	var sent [][]byte
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		sent = append(sent, b)
		if !bytes.Contains(b, []byte(`"reasoning_content"`)) {
			w.WriteHeader(http.StatusBadRequest)
			_, _ = w.Write([]byte(`{"error":{"message":"The ` + "`reasoning_content`" + ` in the thinking mode must be passed back to the API."}}`))
			return
		}
		_, _ = w.Write([]byte(`{"ok":true}`))
	}))
	defer srv.Close()

	send := func(body string) (*http.Response, []byte) {
		req, err := http.NewRequest(http.MethodPost, srv.URL, bytes.NewReader([]byte(body)))
		require.NoError(t, err)
		resp, err := srv.Client().Do(req)
		require.NoError(t, err)
		resp, got, err := resendWithReasoningContent(srv.Client(), req, resp, []byte(body))
		require.NoError(t, err)
		return resp, got
	}

	// The 400 is answered with one resend carrying the filled body.
	resp, got := send(loop)
	defer resp.Body.Close()
	assert.Equal(t, http.StatusOK, resp.StatusCode)
	assert.Contains(t, string(got), `"reasoning_content":""`)
	assert.Len(t, sent, 2)

	// Nothing to fill: the 400 reaches the caller whole, no resend.
	sent = nil
	noLoop := `{"messages":[{"role":"user","content":"hi"}]}`
	resp2, got2 := send(noLoop)
	defer resp2.Body.Close()
	assert.Equal(t, http.StatusBadRequest, resp2.StatusCode)
	assert.Equal(t, noLoop, string(got2))
	errBody, _ := io.ReadAll(resp2.Body)
	assert.Contains(t, string(errBody), "thinking mode")
	assert.Len(t, sent, 1)
}
