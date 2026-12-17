// Minimal JSON reader for the .sub4 meta block (config + chunk names). Numbers are doubles; \uXXXX -> UTF-8.
#pragma once
#include <map>
#include <string>
#include <vector>

namespace sub4 {

struct Json {
  enum Type { Null, Bool, Num, Str, Arr, Obj } type = Null;
  bool                        b = false;
  double                      num = 0;
  std::string                 str;
  std::vector<Json>           arr;
  std::map<std::string, Json> obj;

  bool        is_null() const { return type == Null; }
  const Json& operator[](const std::string& k) const;  // a null value when missing
  double      number(const std::string& k, double def) const;
  std::string string(const std::string& k, const std::string& def) const;

  static bool parse(const std::string& text, Json& out, std::string* err);
};

}  // namespace sub4
