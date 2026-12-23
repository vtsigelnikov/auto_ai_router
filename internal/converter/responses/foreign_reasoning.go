package responses

import (
	"bytes"

	"github.com/mixaill76/auto_ai_router/internal/jsonscan"
)

// DropReasoningHistory removes from a Responses input the reasoning only the
// account that made it can read (encrypted, id-only, rs_ references) and the
// ids that pair messages and tool calls with it; plain-text reasoning stays.
// The ids go even when no reasoning is there to drop: an fc_ id alone makes
// OpenAI ask for the reasoning item it was stored with.
func DropReasoningHistory(body []byte) ([]byte, bool) {
	top, ok := jsonscan.ScanTop(body)
	if !ok {
		return body, false
	}
	inputRaw, offset, ok := top.RawSpan("input")
	if !ok || len(inputRaw) == 0 || inputRaw[0] != '[' {
		return body, false
	}
	items, types, ok := jsonscan.ScanArrayMembers(inputRaw, "type")
	if !ok {
		return body, false
	}
	kept := make([][]byte, 0, len(items))
	changed := false
	for i, item := range items {
		itemType, typeOK := codexItemType(types[i])
		if !typeOK {
			return body, false
		}
		itemTop, scanned := jsonscan.ScanTop(item)
		switch {
		case !scanned:
			kept = append(kept, item)
		case itemType == "reasoning" && !portableReasoning(itemTop),
			(itemType == "item_reference" || itemType == "") && referencesReasoning(itemTop):
			changed = true
		case pairedWithReasoning[itemType] && itemTop.Has("id"):
			kept = append(kept, itemTop.Rewrite(jsonscan.Edit{Name: "id"}))
			changed = true
		default:
			kept = append(kept, item)
		}
	}
	if !changed {
		return body, false
	}
	return jsonscan.SpliceArray(body, offset, len(inputRaw), kept), true
}

// pairedWithReasoning lists the item types a provider ties by id to the reasoning before them.
// web_search_call: "Item 'ws_…' of type 'web_search_call' was provided without its required
// 'reasoning' item"; gpt-6.1-terra takes it, and mcp_call, without its id. Not listed:
// code_interpreter_call, file_search_call and image_generation_call are refused without one.
var pairedWithReasoning = map[string]bool{"message": true, "function_call": true, "custom_tool_call": true, "web_search_call": true, "mcp_call": true}

// portableReasoning reports reasoning with its own text and no encrypted_content.
func portableReasoning(item *jsonscan.Top) bool {
	if raw, ok := item.Raw("encrypted_content"); ok && len(raw) > 2 && raw[0] == '"' {
		return false
	}
	return nonEmptyArray(item, "summary") || nonEmptyArray(item, "content")
}

func nonEmptyArray(item *jsonscan.Top, name string) bool {
	raw, ok := item.Raw(name)
	return ok && raw[0] == '[' && len(bytes.TrimSpace(raw[1:len(raw)-1])) > 0
}

func referencesReasoning(item *jsonscan.Top) bool {
	raw, ok := item.Raw("id")
	return ok && bytes.HasPrefix(raw, reasoningIDPrefix)
}

var reasoningIDPrefix = []byte(`"rs_`)
