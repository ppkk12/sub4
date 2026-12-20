// OpenAI-compatible HTTP server on 127.0.0.1: POST /v1/chat/completions (plain and streamed), GET /v1/models,
// GET /status, and a chat page at /. One conversation is computed at a time; other requests wait, /status always answers.
#pragma once
#include <cstdint>
#include <string>

#include "model/chat_session.h"

namespace sub4 {

struct ServeOptions {
  uint16_t    port = 8080;
  std::string model = "sub4";  // the name reported to clients
  Sampling    sampling;        // defaults for fields a request leaves out
  bool        thinking = true;
  uint32_t    max_draft = 3;
  bool        open_browser = false;  // show the chat page once the server listens
};

int serve(Engine& e, const ChatFormat& f, const ServeOptions& o);  // runs until Ctrl+C

}  // namespace sub4
