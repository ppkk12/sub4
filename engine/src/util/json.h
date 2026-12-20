// Minimal JSON reader and writer (.sub4 meta block, HTTP API). Numbers are doubles; \uXXXX -> UTF-8.
#pragma once
#include <map>
#include <string>
#include <vector>

namespace sub4 {

struct Json {
  enum Type { Null, Bool, Num, Str, Arr, Obj } type = Null;
  bool                        b = false;
  double                      num = 0;
  std::string                 str;   // the text of a string, or a number as it was written
  std::vector<Json>           arr;
  std::map<std::string, Json> obj;
  std::vector<std::string>    keys;  // of obj, in the order of the text

  bool        is_null() const { return type == Null; }
  const Json& operator[](const std::string& k) const;  // a null value when missing
  double      number(const std::string& k, double def) const;
  std::string string(const std::string& k, const std::string& def) const;

  // whole: nothing but white space may follow the value, and numbers must be valid JSON.
  static bool parse(const std::string& text, Json& out, std::string* err, bool whole = false);
  std::string dump() const;  // the same text as Python's json.dumps(x, ensure_ascii=False), which the model was trained on
  static std::string quote(const std::string& s);
};

}  // namespace sub4
