package proxy

import (
	"bytes"
	"context"
	"net/http"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/converter/responses"
)

var (
	invalidEncryptedContentCode = []byte(`"invalid_encrypted_content"`)
	// OpenAI: "Item 'fc_…' of type 'function_call' was provided without its required 'reasoning' item: 'rs_…'."
	missingReasoningItem = []byte("without its required 'reasoning' item")
)

// reasoningRoute: the conversation's encrypted reasoning goes as the client sent it until an account refuses it.
type reasoningRoute struct {
	refused bool
}

type reasoningRouteKey struct{}

func withReasoningRoute(r *http.Request) *http.Request {
	return r.WithContext(context.WithValue(r.Context(), reasoningRouteKey{}, &reasoningRoute{}))
}

func reasoningRouteFrom(ctx context.Context) *reasoningRoute {
	route, _ := ctx.Value(reasoningRouteKey{}).(*reasoningRoute)
	return route
}

// dropForeignReasoning cleans a passthrough body once an account refused its reasoning; AIR peers decide on their own.
func (req *credentialPreparedRequest) dropForeignReasoning(ctx context.Context, cred *config.CredentialConfig) {
	route := reasoningRouteFrom(ctx)
	if route == nil || !route.refused || !req.passthroughResponses || cred.IsProxyLike() {
		return
	}
	if body, changed := responses.DropReasoningHistory(req.body); changed {
		req.body = body
	}
}

// isForeignReasoningRejection reads an error body or a stream's first error event:
// reasoning the account cannot read, or a tool call whose reasoning is missing.
func isForeignReasoningRejection(statusCode int, body []byte) bool {
	return statusCode >= http.StatusBadRequest &&
		(bytes.Contains(body, invalidEncryptedContentCode) || bytes.Contains(body, missingReasoningItem))
}

// retryAfterForeignReasoning makes the first refusal retry, refusing account included, without the reasoning.
func retryAfterForeignReasoning(r *http.Request, cred *config.CredentialConfig, statusCode int, body []byte, triedCreds map[string]bool) bool {
	route := reasoningRouteFrom(r.Context())
	if route == nil || route.refused || !isForeignReasoningRejection(statusCode, body) {
		return false
	}
	route.refused = true
	delete(triedCreds, cred.Name)
	return true
}
