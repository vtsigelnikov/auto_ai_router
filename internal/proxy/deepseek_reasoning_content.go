package proxy

import (
	"bytes"
	"io"
	"net/http"

	"github.com/mixaill76/auto_ai_router/internal/converter/openai"
)

// resendWithReasoningContent answers DeepSeek thinking mode's 400 ("The
// `reasoning_content` in the thinking mode must be passed back to the API")
// by sending the request once more with reasoning_content filled in on the
// current tool loop (openai.FillMissingReasoningContent). Any other answer is
// returned as it came, with the request body that produced it.
func resendWithReasoningContent(client *http.Client, req *http.Request, resp *http.Response, body []byte) (*http.Response, []byte, error) {
	if resp.StatusCode != http.StatusBadRequest {
		return resp, body, nil
	}
	errBody, _ := io.ReadAll(io.LimitReader(resp.Body, maxRetryBodyScan))
	// Put back what was read, so any other 400 reaches the caller whole.
	resp.Body = struct {
		io.Reader
		io.Closer
	}{io.MultiReader(bytes.NewReader(errBody), resp.Body), resp.Body}
	if !bytes.Contains(errBody, []byte("reasoning_content")) {
		return resp, body, nil
	}
	filled := openai.FillMissingReasoningContent(body)
	if bytes.Equal(filled, body) {
		return resp, body, nil
	}
	_ = resp.Body.Close()
	retry := req.Clone(req.Context())
	retry.Body = io.NopCloser(bytes.NewReader(filled))
	retry.GetBody = func() (io.ReadCloser, error) { return io.NopCloser(bytes.NewReader(filled)), nil }
	retry.ContentLength = int64(len(filled))
	resp, err := client.Do(retry) //nolint:gosec // G704: the URL of the attempt being resent, from the credential's configuration
	return resp, filled, err
}
