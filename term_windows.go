//go:build windows

package main

import (
	"os"
	"syscall"
	"unsafe"
)

func enableVirtualTerminal() bool {
	kernel32 := syscall.NewLazyDLL("kernel32.dll")
	getMode := kernel32.NewProc("GetConsoleMode")
	setMode := kernel32.NewProc("SetConsoleMode")
	const enableVirtualTerminalProcessing = 0x0004
	h := syscall.Handle(os.Stdout.Fd())
	var mode uint32
	r1, _, _ := getMode.Call(uintptr(h), uintptr(unsafe.Pointer(&mode)))
	if r1 == 0 {
		return false
	}
	setMode.Call(uintptr(h), uintptr(mode|enableVirtualTerminalProcessing))
	return true
}
