package main

import (
	"bufio"
	"bytes"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"time"

	"github.com/charmbracelet/lipgloss"
)

const (
	ollamaBaseURL = "http://localhost:11434"
	version       = "0.1.0"
)

var (
	// Styles
	titleStyle = lipgloss.NewStyle().
			Bold(true).
			Foreground(lipgloss.Color("#7D56F4")).
			PaddingLeft(1)

	infoStyle = lipgloss.NewStyle().
			Foreground(lipgloss.Color("#7D56F4"))

	successStyle = lipgloss.NewStyle().
			Foreground(lipgloss.Color("#04B575")).
			Bold(true)

	errorStyle = lipgloss.NewStyle().
			Foreground(lipgloss.Color("#FF0000")).
			Bold(true)

	promptStyle = lipgloss.NewStyle().
			Foreground(lipgloss.Color("#FFA500")).
			Bold(true)

	catArt = `
   /\_/\  
  ( o.o ) 
   > ^ <
  /|   |\
 (_|   |_)
`
)

// OllamaModel represents a model from Ollama
type OllamaModel struct {
	Name       string `json:"name"`
	ModifiedAt string `json:"modified_at"`
	Size       int64  `json:"size"`
}

// OllamaModelsResponse represents the response from /api/tags
type OllamaModelsResponse struct {
	Models []OllamaModel `json:"models"`
}

// OllamaChatRequest represents a chat request to Ollama
type OllamaChatRequest struct {
	Model    string          `json:"model"`
	Messages []OllamaMessage `json:"messages"`
	Stream   bool            `json:"stream"`
}

// OllamaMessage represents a chat message
type OllamaMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

// OllamaChatResponse represents a chat response from Ollama
type OllamaChatResponse struct {
	Model     string        `json:"model"`
	CreatedAt string        `json:"created_at"`
	Message   OllamaMessage `json:"message"`
	Done      bool          `json:"done"`
}

func main() {
	// CLI flags
	listModels := flag.Bool("list-models", false, "List available Ollama models")
	model := flag.String("model", "", "Ollama model to use (required)")
	flag.StringVar(model, "m", "", "Ollama model to use (shorthand)")
	showVersion := flag.Bool("version", false, "Show version")
	flag.Parse()

	if *showVersion {
		fmt.Printf("odev version %s\n", version)
		return
	}

	if *listModels {
		if err := listOllamaModels(); err != nil {
			fmt.Fprintf(os.Stderr, "Error: %v\n", err)
			os.Exit(1)
		}
		return
	}

	// Get target directory (default to current directory)
	targetDir := "."
	if flag.NArg() > 0 {
		targetDir = flag.Arg(0)
	}

	absDir, err := filepath.Abs(targetDir)
	if err != nil {
		fmt.Fprintf(os.Stderr, "Error resolving path: %v\n", err)
		os.Exit(1)
	}

	// If no model specified, let user choose
	if *model == "" {
		selectedModel, err := selectModel()
		if err != nil {
			fmt.Fprintf(os.Stderr, "Error: %v\n", err)
			os.Exit(1)
		}
		*model = selectedModel
	}

	// Check if Ollama is running
	if !isOllamaRunning() {
		fmt.Fprintln(os.Stderr, "Error: Ollama is not running")
		fmt.Fprintln(os.Stderr, "Please start Ollama first: https://ollama.ai")
		os.Exit(1)
	}

	// Start interactive session
	if err := startSession(*model, absDir); err != nil {
		fmt.Fprintf(os.Stderr, "Error: %v\n", err)
		os.Exit(1)
	}
}

func isOllamaRunning() bool {
	resp, err := http.Get(ollamaBaseURL + "/api/tags")
	if err != nil {
		return false
	}
	defer resp.Body.Close()
	return resp.StatusCode == 200
}

func listOllamaModels() error {
	resp, err := http.Get(ollamaBaseURL + "/api/tags")
	if err != nil {
		return fmt.Errorf("failed to connect to Ollama: %w (is Ollama running?)", err)
	}
	defer resp.Body.Close()

	var modelsResp OllamaModelsResponse
	if err := json.NewDecoder(resp.Body).Decode(&modelsResp); err != nil {
		return fmt.Errorf("failed to decode response: %w", err)
	}

	if len(modelsResp.Models) == 0 {
		fmt.Println("No models found. Pull a model with: ollama pull <model-name>")
		return nil
	}

	fmt.Println("Available Ollama models:")
	for _, model := range modelsResp.Models {
		sizeGB := float64(model.Size) / (1024 * 1024 * 1024)
		fmt.Printf("  - %s (%.2f GB)\n", model.Name, sizeGB)
	}
	return nil
}

func startSession(model, dir string) error {
	// Display ASCII cat and header
	fmt.Println(infoStyle.Render(catArt))
	fmt.Println(titleStyle.Render(fmt.Sprintf("🐱 ocat v%s", version)))
	fmt.Println(infoStyle.Render(fmt.Sprintf("📁 Working directory: %s", dir)))
	fmt.Println(infoStyle.Render(fmt.Sprintf("🤖 Model: %s", model)))
	fmt.Println()
	
	// Show loading while indexing
	done := make(chan bool)
	go showSpinner("Indexing directory", done)
	
	context, err := buildDirectoryContext(dir)
	done <- true
	time.Sleep(50 * time.Millisecond) // Let spinner finish
	
	if err != nil {
		return fmt.Errorf("failed to build context: %w", err)
	}

	fileCount := len(strings.Split(strings.TrimSpace(context), "\n"))
	fmt.Println(successStyle.Render(fmt.Sprintf("✓ Indexed %d files", fileCount)))
	fmt.Println()
	fmt.Println("Type your message (or 'exit' to quit)")
	fmt.Println(strings.Repeat("─", 50))

	// Initialize conversation with system context
	messages := []OllamaMessage{
		{
			Role: "system",
			Content: fmt.Sprintf(`You are a helpful AI assistant working in a local development environment.
You have access to the following directory structure:

%s

You can perform the following actions:

1. Create files:
<CREATE_FILE path="relative/path/to/file.ext">
file content here
</CREATE_FILE>

2. Update files:
<UPDATE_FILE path="relative/path/to/file.ext">
updated content here
</UPDATE_FILE>

3. Run commands:
<RUN_COMMAND>
command to execute
</RUN_COMMAND>

Examples:
- <RUN_COMMAND>npm install express</RUN_COMMAND>
- <RUN_COMMAND>git commit -m "initial commit"</RUN_COMMAND>
- <RUN_COMMAND>go mod init myproject</RUN_COMMAND>

The user will be asked to confirm before any file is written or command is executed.
Be concise and helpful. Focus on practical solutions.`, context),
		},
	}

	scanner := bufio.NewScanner(os.Stdin)
	for {
		fmt.Print(promptStyle.Render("\n> "))
		if !scanner.Scan() {
			break
		}

		userInput := strings.TrimSpace(scanner.Text())
		if userInput == "" {
			continue
		}
		if userInput == "exit" || userInput == "quit" {
			fmt.Println(infoStyle.Render("\n👋 Goodbye!"))
			break
		}

		// Add user message
		messages = append(messages, OllamaMessage{
			Role:    "user",
			Content: userInput,
		})

		// Show thinking spinner
		done := make(chan bool)
		responseChan := make(chan string)
		errorChan := make(chan error)
		
		go showSpinner("Thinking", done)
		
		// Get response from Ollama in background
		startTime := time.Now()
		go func() {
			response, err := chatWithOllama(model, messages)
			if err != nil {
				errorChan <- err
				return
			}
			responseChan <- response
		}()
		
		// Wait for response or error
		var response string
		select {
		case err := <-errorChan:
			done <- true
			time.Sleep(50 * time.Millisecond)
			fmt.Fprintf(os.Stderr, errorStyle.Render("\n✗ Error: %v\n"), err)
			continue
		case response = <-responseChan:
			done <- true
			time.Sleep(50 * time.Millisecond)
			
			// Calculate and display response time
			elapsed := time.Since(startTime)
			fmt.Printf("\n%s\n", infoStyle.Render(fmt.Sprintf("⏱️  Response time: %.1fs", elapsed.Seconds())))
		}

		// Add assistant response to history
		messages = append(messages, OllamaMessage{
			Role:    "assistant",
			Content: response,
		})

		// Parse and handle file operations
		if err := handleFileOperations(response, dir); err != nil {
			fmt.Fprintf(os.Stderr, "File operation error: %v\n", err)
		}
	}

	return scanner.Err()
}

func buildDirectoryContext(dir string) (string, error) {
	var context strings.Builder
	context.WriteString("Directory structure:\n")

	err := filepath.Walk(dir, func(path string, info os.FileInfo, err error) error {
		if err != nil {
			return err
		}

		// Skip hidden files and common directories to ignore
		name := filepath.Base(path)
		if strings.HasPrefix(name, ".") || name == "node_modules" || name == "vendor" {
			if info.IsDir() {
				return filepath.SkipDir
			}
			return nil
		}

		relPath, err := filepath.Rel(dir, path)
		if err != nil {
			return err
		}

		if info.IsDir() {
			context.WriteString(fmt.Sprintf("  📁 %s/\n", relPath))
		} else {
			context.WriteString(fmt.Sprintf("  📄 %s\n", relPath))
		}

		return nil
	})

	return context.String(), err
}

func chatWithOllama(model string, messages []OllamaMessage) (string, error) {
	reqBody := OllamaChatRequest{
		Model:    model,
		Messages: messages,
		Stream:   false,
	}

	jsonData, err := json.Marshal(reqBody)
	if err != nil {
		return "", err
	}

	resp, err := http.Post(
		ollamaBaseURL+"/api/chat",
		"application/json",
		bytes.NewBuffer(jsonData),
	)
	if err != nil {
		return "", fmt.Errorf("failed to connect to Ollama: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != 200 {
		body, _ := io.ReadAll(resp.Body)
		return "", fmt.Errorf("Ollama API error: %s", string(body))
	}

	var chatResp OllamaChatResponse
	if err := json.NewDecoder(resp.Body).Decode(&chatResp); err != nil {
		return "", err
	}

	fmt.Println("\n" + chatResp.Message.Content)
	return chatResp.Message.Content, nil
}

func showSpinner(message string, done chan bool) {
	spinChars := []string{"⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"}
	i := 0
	
	for {
		select {
		case <-done:
			// Clear the line
			fmt.Print("\r" + strings.Repeat(" ", len(message)+3) + "\r")
			return
		default:
			fmt.Printf("\r%s %s", infoStyle.Render(spinChars[i]), message)
			i = (i + 1) % len(spinChars)
			time.Sleep(80 * time.Millisecond)
		}
	}
}

func handleFileOperations(response, baseDir string) error {
	// Parse and execute commands first
	commands := parseCommands(response)
	for _, cmd := range commands {
		if err := confirmAndRunCommand(cmd, baseDir); err != nil {
			fmt.Fprintf(os.Stderr, "Command execution error: %v\n", err)
		}
	}

	// Then handle file operations
	createFiles := parseFileOperation(response, "CREATE_FILE")
	for path, content := range createFiles {
		if err := confirmAndWriteFile(path, content, baseDir, false); err != nil {
			return err
		}
	}

	updateFiles := parseFileOperation(response, "UPDATE_FILE")
	for path, content := range updateFiles {
		if err := confirmAndWriteFile(path, content, baseDir, true); err != nil {
			return err
		}
	}

	return nil
}

func parseFileOperation(text, operation string) map[string]string {
	result := make(map[string]string)
	openTag := fmt.Sprintf("<%s path=\"", operation)
	closeTag := fmt.Sprintf("</%s>", operation)

	for {
		start := strings.Index(text, openTag)
		if start == -1 {
			break
		}

		pathStart := start + len(openTag)
		pathEnd := strings.Index(text[pathStart:], "\">")
		if pathEnd == -1 {
			break
		}
		pathEnd += pathStart

		path := text[pathStart:pathEnd]
		contentStart := pathEnd + 2

		contentEnd := strings.Index(text[contentStart:], closeTag)
		if contentEnd == -1 {
			break
		}
		contentEnd += contentStart

		content := strings.TrimSpace(text[contentStart:contentEnd])
		result[path] = content

		text = text[contentEnd+len(closeTag):]
	}

	return result
}

func confirmAndWriteFile(path, content, baseDir string, isUpdate bool) error {
	fullPath := filepath.Join(baseDir, path)

	action := "Create"
	if isUpdate {
		action = "Update"
	}

	fmt.Printf("\n%s file: %s\n", infoStyle.Render("📝 "+action), path)
	fmt.Println("Preview:")
	fmt.Println(strings.Repeat("─", 50))
	lines := strings.Split(content, "\n")
	for i, line := range lines {
		if i < 10 {
			fmt.Println(line)
		} else {
			fmt.Printf(infoStyle.Render("... (%d more lines)\n"), len(lines)-10)
			break
		}
	}
	fmt.Println(strings.Repeat("─", 50))

	fmt.Print(promptStyle.Render("Confirm? (Y/n): "))
	scanner := bufio.NewScanner(os.Stdin)
	if !scanner.Scan() {
		return fmt.Errorf("failed to read confirmation")
	}

	response := strings.ToLower(strings.TrimSpace(scanner.Text()))
	if response != "" && response != "y" && response != "yes" {
		fmt.Println(errorStyle.Render("❌ Cancelled"))
		return nil
	}

	// Create directory if it doesn't exist
	dir := filepath.Dir(fullPath)
	if err := os.MkdirAll(dir, 0755); err != nil {
		return fmt.Errorf("failed to create directory: %w", err)
	}

	// Write file
	if err := os.WriteFile(fullPath, []byte(content), 0644); err != nil {
		return fmt.Errorf("failed to write file: %w", err)
	}

	fmt.Println(successStyle.Render(fmt.Sprintf("✓ %s %s", action, path)))
	return nil
}

func parseCommands(text string) []string {
	var commands []string
	openTag := "<RUN_COMMAND>"
	closeTag := "</RUN_COMMAND>"

	for {
		start := strings.Index(text, openTag)
		if start == -1 {
			break
		}

		contentStart := start + len(openTag)
		contentEnd := strings.Index(text[contentStart:], closeTag)
		if contentEnd == -1 {
			break
		}
		contentEnd += contentStart

		command := strings.TrimSpace(text[contentStart:contentEnd])
		if command != "" {
			commands = append(commands, command)
		}

		text = text[contentEnd+len(closeTag):]
	}

	return commands
}

func confirmAndRunCommand(command, baseDir string) error {
	fmt.Printf("\n%s %s\n", infoStyle.Render("🔧 Run command:"), command)
	fmt.Print(promptStyle.Render("Confirm? (Y/n): "))
	
	scanner := bufio.NewScanner(os.Stdin)
	if !scanner.Scan() {
		return fmt.Errorf("failed to read confirmation")
	}

	response := strings.ToLower(strings.TrimSpace(scanner.Text()))
	if response != "" && response != "y" && response != "yes" {
		fmt.Println(errorStyle.Render("❌ Cancelled"))
		return nil
	}

	// Execute command in the base directory
	fmt.Println("\nExecuting...")
	fmt.Println(strings.Repeat("─", 50))

	// Detect OS and use appropriate shell
	var cmd *exec.Cmd
	if runtime.GOOS == "windows" {
		// Windows: use cmd /c
		cmd = exec.Command("cmd", "/c", command)
	} else {
		// Unix-like (Linux, Mac): use sh -c
		cmd = exec.Command("sh", "-c", command)
	}
	
	cmd.Dir = baseDir
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr

	if err := cmd.Run(); err != nil {
		return fmt.Errorf("command failed: %w", err)
	}

	fmt.Println(strings.Repeat("─", 50))
	fmt.Println(successStyle.Render("✓ Command completed"))
	return nil
}

func selectModel() (string, error) {
	resp, err := http.Get(ollamaBaseURL + "/api/tags")
	if err != nil {
		return "", fmt.Errorf("failed to connect to Ollama: %w (is Ollama running?)", err)
	}
	defer resp.Body.Close()

	var modelsResp OllamaModelsResponse
	if err := json.NewDecoder(resp.Body).Decode(&modelsResp); err != nil {
		return "", fmt.Errorf("failed to decode response: %w", err)
	}

	if len(modelsResp.Models) == 0 {
		return "", fmt.Errorf("no models found. Pull a model with: ollama pull <model-name>")
	}

	// If only one model, use it automatically
	if len(modelsResp.Models) == 1 {
		modelName := modelsResp.Models[0].Name
		fmt.Println(successStyle.Render(fmt.Sprintf("📦 Auto-selected model: %s", modelName)))
		return modelName, nil
	}

	// Multiple models - let user choose
	fmt.Println(titleStyle.Render("Available models:"))
	for i, model := range modelsResp.Models {
		sizeGB := float64(model.Size) / (1024 * 1024 * 1024)
		fmt.Printf("  %s) %s %s\n", 
			promptStyle.Render(fmt.Sprintf("%d", i+1)), 
			model.Name, 
			infoStyle.Render(fmt.Sprintf("(%.2f GB)", sizeGB)))
	}

	fmt.Print(promptStyle.Render(fmt.Sprintf("\nSelect a model (1-%d): ", len(modelsResp.Models))))
	scanner := bufio.NewScanner(os.Stdin)
	if !scanner.Scan() {
		return "", fmt.Errorf("failed to read input")
	}

	var selection int
	_, err = fmt.Sscanf(scanner.Text(), "%d", &selection)
	if err != nil || selection < 1 || selection > len(modelsResp.Models) {
		return "", fmt.Errorf("invalid selection")
	}

	selectedModel := modelsResp.Models[selection-1].Name
	return selectedModel, nil
}