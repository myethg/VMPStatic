//go:build !windows

package main

import "os"

func enableVirtualTerminal() bool {
	if os.Getenv("NO_COLOR") != "" {
		return false
	}
	return true
}
