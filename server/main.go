// searchd serves dense, lexical and hybrid search over a bundle directory.
//
//	searchd -bundle artifacts/bundle -addr 127.0.0.1:8080 [-log queries.ndjson]
package main

import (
	"context"
	"flag"
	"log"
	"net/http"
	"os"
	"os/signal"
	"syscall"
	"time"
)

func main() {
	bundle := flag.String("bundle", "artifacts/bundle", "directory written by python -m hybridsearch.bundle")
	addr := flag.String("addr", "127.0.0.1:8080", "listen address")
	logPath := flag.String("log", "", "append one JSON line per query to this file")
	flag.Parse()

	began := time.Now()
	engine, err := LoadEngine(*bundle)
	if err != nil {
		log.Fatal(err)
	}
	var queryLog *os.File
	if *logPath != "" {
		if queryLog, err = os.OpenFile(*logPath, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o644); err != nil {
			log.Fatal(err)
		}
		defer queryLog.Close()
	}
	var server *Server
	if queryLog != nil { // a nil *os.File stored in an io.Writer would not compare equal to nil

		server = NewServer(engine, queryLog)
	} else {
		server = NewServer(engine, nil)
	}
	httpServer := &http.Server{Addr: *addr, Handler: server.Handler(), ReadHeaderTimeout: 5 * time.Second}
	stop := make(chan os.Signal, 1)
	done := make(chan struct{})
	signal.Notify(stop, syscall.SIGINT, syscall.SIGTERM)
	go func() {
		<-stop
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		_ = httpServer.Shutdown(ctx)
		close(done)
	}()
	log.Printf("searchd: %d documents, %d dimensions, kernel %s, loaded in %s, listening on %s", len(engine.Docs), engine.Embedder.Dim, KernelName(), time.Since(began).Round(time.Millisecond), *addr)
	if err := httpServer.ListenAndServe(); err != http.ErrServerClosed {
		log.Fatal(err)
	}
	<-done
}
