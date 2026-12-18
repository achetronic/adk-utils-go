// SPDX-FileCopyrightText: 2026 Alby Hernández <hola@achetronic.com>
// SPDX-License-Identifier: Apache-2.0

package filesystem

import (
	"context"
	"encoding/json"
	"fmt"
	"io/fs"
	"net/url"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"google.golang.org/adk/v2/artifact"
	"google.golang.org/genai"
)

const userScopedArtifactKey = "user"

// FilesystemService implements artifact.Service using the local filesystem.
//
// Artifacts are stored as JSON files under:
//
//	{BasePath}/{appName}/{userID}/{sessionID}/{fileName}/{version}.json
//
// User-scoped artifacts (filenames prefixed with "user:") are stored under
// the "user" session key, making them accessible across all sessions for a
// given (appName, userID) pair.
type FilesystemService struct {
	basePath string
	mu       sync.RWMutex
}

// FilesystemServiceConfig holds configuration for FilesystemService.
type FilesystemServiceConfig struct {
	// BasePath is the root directory for artifact storage.
	BasePath string
}

// NewFilesystemService creates a new filesystem-backed artifact service.
// The base directory is created if it does not exist.
func NewFilesystemService(cfg FilesystemServiceConfig) (*FilesystemService, error) {
	if cfg.BasePath == "" {
		return nil, fmt.Errorf("BasePath is required")
	}

	if err := os.MkdirAll(cfg.BasePath, 0o755); err != nil {
		return nil, fmt.Errorf("failed to create base directory: %w", err)
	}

	return &FilesystemService{
		basePath: cfg.BasePath,
	}, nil
}

func (s *FilesystemService) artifactDir(appName, userID, sessionID, fileName string) string {
	if fileHasUserNamespace(fileName) {
		sessionID = userScopedArtifactKey
	}
	return filepath.Join(s.basePath, appName, userID, sessionID, fileName)
}

func (s *FilesystemService) versionPath(appName, userID, sessionID, fileName string, version int64) string {
	return filepath.Join(s.artifactDir(appName, userID, sessionID, fileName), fmt.Sprintf("%d.json", version))
}

func metadataPath(path string) string { return path + ".meta" }

func canonicalURI(path string) (string, error) {
	absolutePath, err := filepath.Abs(path)
	if err != nil {
		return "", fmt.Errorf("failed to resolve artifact path: %w", err)
	}
	return (&url.URL{Scheme: "file", Path: filepath.ToSlash(absolutePath)}).String(), nil
}

func (s *FilesystemService) sessionDir(appName, userID, sessionID string) string {
	return filepath.Join(s.basePath, appName, userID, sessionID)
}

func fileHasUserNamespace(filename string) bool {
	return strings.HasPrefix(filename, "user:")
}

// Save implements artifact.Service.
func (s *FilesystemService) Save(_ context.Context, req *artifact.SaveRequest) (*artifact.SaveResponse, error) {
	if err := req.Validate(); err != nil {
		return nil, fmt.Errorf("request validation failed: %w", err)
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	dir := s.artifactDir(req.AppName, req.UserID, req.SessionID, req.FileName)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return nil, fmt.Errorf("failed to create artifact directory: %w", err)
	}

	nextVersion := int64(0)
	if latest, err := s.latestVersion(dir); err == nil {
		nextVersion = latest + 1
	}

	data, err := json.Marshal(req.Part)
	if err != nil {
		return nil, fmt.Errorf("failed to marshal artifact: %w", err)
	}

	customMetadata := make(map[string]string, len(req.CustomMetadata))
	for key, value := range req.CustomMetadata {
		customMetadata[key] = fmt.Sprint(value)
	}
	metadata, err := json.Marshal(customMetadata)
	if err != nil {
		return nil, fmt.Errorf("failed to marshal artifact metadata: %w", err)
	}

	path := s.versionPath(req.AppName, req.UserID, req.SessionID, req.FileName, nextVersion)
	if err := os.WriteFile(path, data, 0o644); err != nil {
		return nil, fmt.Errorf("failed to write artifact: %w", err)
	}
	if len(customMetadata) > 0 {
		if err := os.WriteFile(metadataPath(path), metadata, 0o644); err != nil {
			_ = os.Remove(path)
			_ = os.Remove(metadataPath(path))
			return nil, fmt.Errorf("failed to write artifact metadata: %w", err)
		}
	}

	return &artifact.SaveResponse{Version: nextVersion}, nil
}

// Load implements artifact.Service.
func (s *FilesystemService) Load(_ context.Context, req *artifact.LoadRequest) (*artifact.LoadResponse, error) {
	if err := req.Validate(); err != nil {
		return nil, fmt.Errorf("request validation failed: %w", err)
	}

	s.mu.RLock()
	defer s.mu.RUnlock()

	var version int64
	if req.Version != nil {
		version = *req.Version
	} else {
		dir := s.artifactDir(req.AppName, req.UserID, req.SessionID, req.FileName)
		latest, err := s.latestVersion(dir)
		if err != nil {
			return nil, fmt.Errorf("artifact not found: %w", fs.ErrNotExist)
		}
		version = latest
	}

	path := s.versionPath(req.AppName, req.UserID, req.SessionID, req.FileName, version)
	data, err := os.ReadFile(path)
	if err != nil {
		if os.IsNotExist(err) {
			return nil, fmt.Errorf("artifact not found: %w", fs.ErrNotExist)
		}
		return nil, fmt.Errorf("failed to read artifact: %w", err)
	}

	var part genai.Part
	if err := json.Unmarshal(data, &part); err != nil {
		return nil, fmt.Errorf("failed to unmarshal artifact: %w", err)
	}

	return &artifact.LoadResponse{Part: &part}, nil
}

// Delete implements artifact.Service.
func (s *FilesystemService) Delete(_ context.Context, req *artifact.DeleteRequest) error {
	if err := req.Validate(); err != nil {
		return fmt.Errorf("request validation failed: %w", err)
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	if req.Version != nil {
		path := s.versionPath(req.AppName, req.UserID, req.SessionID, req.FileName, *req.Version)
		if err := os.Remove(path); err != nil && !os.IsNotExist(err) {
			return fmt.Errorf("failed to delete artifact version: %w", err)
		}
		if err := os.Remove(metadataPath(path)); err != nil && !os.IsNotExist(err) {
			return fmt.Errorf("failed to delete artifact metadata: %w", err)
		}
		s.cleanEmptyDirs(s.artifactDir(req.AppName, req.UserID, req.SessionID, req.FileName))
		return nil
	}

	dir := s.artifactDir(req.AppName, req.UserID, req.SessionID, req.FileName)
	if err := os.RemoveAll(dir); err != nil && !os.IsNotExist(err) {
		return fmt.Errorf("failed to delete artifact: %w", err)
	}

	return nil
}

// List implements artifact.Service.
func (s *FilesystemService) List(_ context.Context, req *artifact.ListRequest) (*artifact.ListResponse, error) {
	if err := req.Validate(); err != nil {
		return nil, fmt.Errorf("request validation failed: %w", err)
	}

	s.mu.RLock()
	defer s.mu.RUnlock()

	files := make(map[string]bool)

	s.collectArtifactNames(s.sessionDir(req.AppName, req.UserID, req.SessionID), files)

	s.collectArtifactNames(s.sessionDir(req.AppName, req.UserID, userScopedArtifactKey), files)

	fileNames := make([]string, 0, len(files))
	for name := range files {
		fileNames = append(fileNames, name)
	}
	sort.Strings(fileNames)

	return &artifact.ListResponse{FileNames: fileNames}, nil
}

// Versions implements artifact.Service.
func (s *FilesystemService) Versions(_ context.Context, req *artifact.VersionsRequest) (*artifact.VersionsResponse, error) {
	if err := req.Validate(); err != nil {
		return nil, fmt.Errorf("request validation failed: %w", err)
	}

	s.mu.RLock()
	defer s.mu.RUnlock()

	dir := s.artifactDir(req.AppName, req.UserID, req.SessionID, req.FileName)
	versions, err := s.listVersions(dir)
	if err != nil || len(versions) == 0 {
		return nil, fmt.Errorf("artifact not found: %w", fs.ErrNotExist)
	}

	return &artifact.VersionsResponse{Versions: versions}, nil
}

// GetArtifactVersion implements artifact.Service. Returns the metadata for a
// specific version of an artifact (or the latest version when req.Version is nil).
func (s *FilesystemService) GetArtifactVersion(_ context.Context, req *artifact.GetArtifactVersionRequest) (*artifact.GetArtifactVersionResponse, error) {
	if err := req.Validate(); err != nil {
		return nil, fmt.Errorf("request validation failed: %w", err)
	}

	s.mu.RLock()
	defer s.mu.RUnlock()

	var version int64
	if req.Version != nil {
		version = *req.Version
	} else {
		dir := s.artifactDir(req.AppName, req.UserID, req.SessionID, req.FileName)
		latest, err := s.latestVersion(dir)
		if err != nil {
			return nil, fmt.Errorf("artifact not found: %w", fs.ErrNotExist)
		}
		version = latest
	}

	path := s.versionPath(req.AppName, req.UserID, req.SessionID, req.FileName, version)
	data, err := os.ReadFile(path)
	if err != nil {
		if os.IsNotExist(err) {
			return nil, fmt.Errorf("artifact not found: %w", fs.ErrNotExist)
		}
		return nil, fmt.Errorf("failed to read artifact: %w", err)
	}

	var part genai.Part
	if err := json.Unmarshal(data, &part); err != nil {
		return nil, fmt.Errorf("failed to unmarshal artifact: %w", err)
	}

	mimeType := "text/plain"
	if part.InlineData != nil && part.InlineData.MIMEType != "" {
		mimeType = part.InlineData.MIMEType
	}

	var createTime time.Time
	if info, err := os.Stat(path); err == nil {
		createTime = info.ModTime()
	}

	customMetadata := make(map[string]any)
	metadataData, err := os.ReadFile(metadataPath(path))
	if err == nil {
		var stored map[string]string
		if err := json.Unmarshal(metadataData, &stored); err != nil {
			return nil, fmt.Errorf("failed to unmarshal artifact metadata: %w", err)
		}
		for key, value := range stored {
			customMetadata[key] = value
		}
	} else if !os.IsNotExist(err) {
		return nil, fmt.Errorf("failed to read artifact metadata: %w", err)
	}

	artifactURI, err := canonicalURI(path)
	if err != nil {
		return nil, err
	}

	return &artifact.GetArtifactVersionResponse{
		ArtifactVersion: &artifact.ArtifactVersion{
			Version:        version,
			CanonicalURI:   artifactURI,
			CustomMetadata: customMetadata,
			MimeType:       mimeType,
			CreateTime:     createTime,
		},
	}, nil
}

func (s *FilesystemService) latestVersion(dir string) (int64, error) {
	versions, err := s.listVersions(dir)
	if err != nil || len(versions) == 0 {
		return 0, fmt.Errorf("no versions found")
	}
	return versions[0], nil
}

func (s *FilesystemService) listVersions(dir string) ([]int64, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, err
	}

	var versions []int64
	for _, entry := range entries {
		if entry.IsDir() {
			continue
		}
		name := entry.Name()
		if !strings.HasSuffix(name, ".json") {
			continue
		}
		numStr := strings.TrimSuffix(name, ".json")
		v, err := strconv.ParseInt(numStr, 10, 64)
		if err != nil {
			continue
		}
		versions = append(versions, v)
	}

	sort.Slice(versions, func(i, j int) bool {
		return versions[i] > versions[j]
	})

	return versions, nil
}

func (s *FilesystemService) collectArtifactNames(sessionDir string, files map[string]bool) {
	entries, err := os.ReadDir(sessionDir)
	if err != nil {
		return
	}
	for _, entry := range entries {
		if !entry.IsDir() {
			continue
		}
		versionDir := filepath.Join(sessionDir, entry.Name())
		vEntries, err := os.ReadDir(versionDir)
		if err != nil {
			continue
		}
		for _, ve := range vEntries {
			if !ve.IsDir() && strings.HasSuffix(ve.Name(), ".json") {
				files[entry.Name()] = true
				break
			}
		}
	}
}

func (s *FilesystemService) cleanEmptyDirs(dir string) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return
	}
	if len(entries) == 0 {
		os.Remove(dir)
	}
}

var _ artifact.Service = (*FilesystemService)(nil)
