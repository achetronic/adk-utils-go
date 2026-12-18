// SPDX-FileCopyrightText: 2026 Alby Hernández <hola@achetronic.com>
// SPDX-License-Identifier: Apache-2.0

package filesystem

import (
	"context"
	"os"
	"path/filepath"
	"testing"

	"google.golang.org/adk/v2/artifact"
	"google.golang.org/genai"
)

func TestArtifactMetadataSidecarsDoNotCreateVersions(t *testing.T) {
	svc := newTestService(t)
	ctx := context.Background()

	if _, err := svc.Save(ctx, &artifact.SaveRequest{
		AppName: "app1", UserID: "user1", SessionID: "sess1", FileName: "doc.txt",
		Part: genai.NewPartFromText("data"), CustomMetadata: map[string]any{"key": "value"},
	}); err != nil {
		t.Fatalf("save failed: %v", err)
	}
	versions, err := svc.Versions(ctx, &artifact.VersionsRequest{AppName: "app1", UserID: "user1", SessionID: "sess1", FileName: "doc.txt"})
	if err != nil {
		t.Fatalf("versions failed: %v", err)
	}
	if len(versions.Versions) != 1 || versions.Versions[0] != 0 {
		t.Fatalf("versions = %#v, want only version 0", versions.Versions)
	}
}

func TestArtifactMetadataSidecarsDoNotCreateArtifacts(t *testing.T) {
	svc := newTestService(t)
	ctx := context.Background()

	if _, err := svc.Save(ctx, &artifact.SaveRequest{
		AppName:        "app1",
		UserID:         "user1",
		SessionID:      "sess1",
		FileName:       "doc.txt",
		Part:           genai.NewPartFromText("data"),
		CustomMetadata: map[string]any{"key": "value"},
	}); err != nil {
		t.Fatalf("save failed: %v", err)
	}

	list, err := svc.List(ctx, &artifact.ListRequest{AppName: "app1", UserID: "user1", SessionID: "sess1"})
	if err != nil {
		t.Fatalf("list failed: %v", err)
	}
	if len(list.FileNames) != 1 || list.FileNames[0] != "doc.txt" {
		t.Fatalf("files = %#v, want only doc.txt", list.FileNames)
	}
}

func TestArtifactMetadataWriteFailureDoesNotLeavePartialVersion(t *testing.T) {
	svc := newTestService(t)
	ctx := context.Background()
	dir := filepath.Join(svc.basePath, "app1", "user1", "sess1", "doc.txt")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatalf("mkdir failed: %v", err)
	}
	if err := os.Mkdir(filepath.Join(dir, "0.json.meta"), 0o755); err != nil {
		t.Fatalf("create blocking metadata path failed: %v", err)
	}

	_, err := svc.Save(ctx, &artifact.SaveRequest{
		AppName: "app1", UserID: "user1", SessionID: "sess1", FileName: "doc.txt",
		Part: genai.NewPartFromText("data"), CustomMetadata: map[string]any{"key": "value"},
	})
	if err == nil {
		t.Fatal("expected metadata write to fail")
	}
	if _, statErr := os.Stat(filepath.Join(dir, "0.json")); !os.IsNotExist(statErr) {
		t.Fatalf("partial artifact was left behind: %v", statErr)
	}
}
