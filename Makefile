.PHONY: build check

build:
	go build -o bin/hib ./cmd/hib

check: build
	go vet ./...
	go test -race ./...
	GOOS=linux GOARCH=amd64 go build ./...
	@./bin/hib >/dev/null 2>&1; code=$$?; \
	if [ $$code -ne 2 ]; then echo "hib with no command exited $$code, want 2"; exit 1; fi
	@echo "check passed"
