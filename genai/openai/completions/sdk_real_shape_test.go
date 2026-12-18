// SPDX-FileCopyrightText: 2026 Alby Hernández <hola@achetronic.com>
// SPDX-License-Identifier: Apache-2.0

package completions

import (
	"encoding/json"
	"testing"

	"github.com/openai/openai-go/v3"
)

func TestSDKContentArrayIsAvailableAsRawJSON(t *testing.T) {
	raw := []byte(`{"role":"assistant","content":[{"type":"thinking","thinking":[{"type":"text","text":"reason"}]},{"type":"text","text":"ok"}]}`)
	var message openai.ChatCompletionMessage
	if err := json.Unmarshal(raw, &message); err != nil {
		t.Fatalf("unmarshal message: %v", err)
	}
	if message.Content == "" {
		t.Fatal("expected SDK to expose array content through typed Content")
	}
	if message.RawJSON() == "" {
		t.Fatal("expected raw message JSON")
	}

	var delta openai.ChatCompletionChunkChoiceDelta
	if err := json.Unmarshal(raw, &delta); err != nil {
		t.Fatalf("unmarshal delta: %v", err)
	}
	if delta.Content == "" || delta.RawJSON() == "" {
		t.Fatal("expected SDK to expose array delta content and raw JSON")
	}
}
