package proxy

import (
	"bytes"
	"context"
	"net/http"
	"slices"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/converter/responses"
)

// reasoningRejections are the refusals of reasoning the account cannot use;
// each is retried once without that reasoning.
var reasoningRejections = [][]byte{
	// Encrypted by another account.
	[]byte(`"invalid_encrypted_content"`),
	// OpenAI: "Item 'fc_…' of type 'function_call' was provided without its required 'reasoning' item: 'rs_…'."
	[]byte("without its required 'reasoning' item"),
	// An item stored by another account, such as a reasoning reference (rs_ id)
	// or a message or tool call sent with its id: "Item with id '…' not found."
	// or "The requested item was created under a different … resource. Use the
	// same resource that created the item to access it."
	[]byte("Item with id '"),
	[]byte("Use the same resource that created the item"),
}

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

// dropForeignReasoning cleans a Responses body sent to the provider as is
// (passthrough) or converted from Chat (responses_only) once an account
// refused its reasoning; AIR peers decide on their own.
func (req *credentialPreparedRequest) dropForeignReasoning(ctx context.Context, cred *config.CredentialConfig) {
	route := reasoningRouteFrom(ctx)
	if route == nil || !route.refused || !(req.passthroughResponses || req.convertedToResponses) || cred.IsProxyLike() {
		return
	}
	if body, changed := responses.DropReasoningHistory(req.body); changed {
		req.body = body
	}
}

// isForeignReasoningRejection reads an error body or a stream's first error event:
// see reasoningRejections.
func isForeignReasoningRejection(statusCode int, body []byte) bool {
	return statusCode >= http.StatusBadRequest &&
		slices.ContainsFunc(reasoningRejections, func(m []byte) bool { return bytes.Contains(body, m) })
}

// retryAfterForeignReasoning makes the first refusal retry, refusing account included, without the reasoning.
// Only a Responses body sent upstream (passthrough or converted from Chat) has
// reasoning to drop; any other request would go again unchanged.
func retryAfterForeignReasoning(prepared *orchestratedRequest, cred *config.CredentialConfig, statusCode int, body []byte, triedCreds map[string]bool) bool {
	if !prepared.passthroughResponses && !prepared.convertedToResponses {
		return false
	}
	route := reasoningRouteFrom(prepared.request.Context())
	if route == nil || route.refused || !isForeignReasoningRejection(statusCode, body) {
		return false
	}
	route.refused = true
	delete(triedCreds, cred.Name)
	return true
}
