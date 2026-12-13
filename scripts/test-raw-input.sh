#!/bin/bash
# 全拼原样字母实机回放（librime + 模型，真实按键）：
#   1. 空格部分上屏（nova-windows#39）：nihaos、nihaozho、nihaobe 按空格上屏「你好」后，留下的和直接打
#      s、zho、be 完全一样（输入、拼音、首选）；接着打完、回车上屏的是打的字母（你好zhong）；
#      nihaosh 连按两次空格是「你好是」，不是内部编码「你好u」。
#   2. 邮箱用户名（nova-windows#40）：test123@、abc0@、john.smith@、first_last@ 整段原样上屏（回车、空格）；
#      nihao2 照常选第 2 个备选，nihao. 照常是「你好。」，a. 照常是「啊。」；
#      退格删掉数字、@ 后回到直接打这几个字母的状态，空格能上屏；自然码 john.smith@ 一样。
# 不碰 ~/Library/NovaSquirrel，独立临时目录，退出即清理。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
APP="${NOVA_APP:-$ROOT/build-release/Build/Products/Release/Squirrel.app}"
FW="$APP/Contents/Frameworks"; SS="$APP/Contents/SharedSupport"
[ -d "$SS/build" ] || { echo "缺少构建产物，请先运行 scripts/build-nova.sh"; exit 1; }
T=$(mktemp -d -t nova-rawinput); trap 'rm -rf "$T"' EXIT
mkdir -p "$T/user" "$T/log" "$T/shared"
for item in "$SS"/*; do
  base="$(basename "$item")"
  if [ "$base" = lua ]; then ln -s "$ROOT/nova-schema/lua" "$T/shared/lua"; else ln -s "$item" "$T/shared/$base"; fi
done

cat > "$T/t.cc" <<'EOF'
#include <chrono>
#include <cstdio>
#include <string>
#include <thread>
#include "librime/src/rime_api.h"
static RimeApi* api; static RimeSessionId sid; static int failures = 0;
static std::string commits;
static void key(int k) {
  api->process_key(sid, k, 0);
  RIME_STRUCT(RimeCommit, cm);
  if (api->get_commit(sid, &cm)) { if (cm.text) commits += cm.text; api->free_commit(&cm); }
}
// {sp} {ret} {bs} 是空格、回车、退格。
static void keys(const std::string& s) {
  for (size_t i = 0; i < s.size(); ++i) {
    if (s[i] == '{') {
      size_t e = s.find('}', i); std::string n = s.substr(i + 1, e - i - 1); i = e;
      key(n == "sp" ? 0x20 : n == "ret" ? 0xff0d : 0xff08);
    } else key((unsigned char)s[i]);
  }
}
static std::string prop(const char* n) { char b[4096] = {0}; api->get_property(sid, n, b, sizeof b); return b; }
static std::string input() { const char* s = api->get_input(sid); return s ? s : ""; }
static std::string top() {
  RIME_STRUCT(RimeContext, c); std::string t;
  if (api->get_context(sid, &c)) { if (c.menu.num_candidates > 0) t = c.menu.candidates[0].text; api->free_context(&c); }
  return t;
}
// 当前状态：输入 | 拼音 | 首选。
static std::string state() { return input() + " | " + prop("nova_qp_raw") + " | " + top(); }
static void expect(const std::string& name, const std::string& got, const std::string& want) {
  if (got == want) std::printf("PASS [%s]: %s\n", name.c_str(), got.c_str());
  else { std::printf("FAIL [%s]: got '%s' want '%s'\n", name.c_str(), got.c_str(), want.c_str()); ++failures; }
}
static void reset(bool quanpin) {
  api->clear_composition(sid);
  api->set_option(sid, "ascii_mode", False);
  api->set_option(sid, "ascii_punct", False);
  api->set_option(sid, "english", True);
  api->set_option(sid, "zrm", quanpin ? False : True);
  api->set_option(sid, "quanpin", quanpin ? True : False);
  api->set_property(sid, "nova_layout", quanpin ? "quanpin" : "zrm");
  api->set_property(sid, "nova_lm_reset", "1");
  commits.clear();
}
// 打 seq 后的状态。
static std::string fresh(const std::string& seq) { reset(true); keys(seq); return state(); }
int main(int argc, char** argv) {
  api = rime_get_api();
  RIME_STRUCT(RimeTraits, tr);
  tr.shared_data_dir = argv[1]; tr.user_data_dir = argv[2]; tr.log_dir = argv[3];
  tr.distribution_code_name = "Squirrel"; tr.distribution_name = "Nova"; tr.distribution_version = "1.0.6";
  tr.app_name = "rime.rawinput";
  api->setup(&tr); api->initialize(&tr); api->join_maintenance_thread();
  sid = api->create_session(); api->select_schema(sid, "nova");
  for (int i = 0; i < 200 && prop("nova_lm_ready") != "1"; ++i) {
    key('a'); std::this_thread::sleep_for(std::chrono::milliseconds(50)); key(0xff08);
  }

  // 1. 空格部分上屏：留下的和直接打末尾那几个字母一样（nova-windows#39）。
  const char* tails[][2] = { {"nihaos", "s"}, {"nihaoz", "z"}, {"nihaoc", "c"}, {"nihaozho", "zho"}, {"nihaobe", "be"},
                             {"nihaosh", "sh"} };
  for (auto& t : tails) {
    std::string want = fresh(t[1]);
    reset(true); keys(std::string(t[0]) + "{sp}");
    expect(std::string("partial_commit_") + t[0], commits, "你好");
    expect(std::string("partial_tail_") + t[0], state(), want);
  }
  reset(true); keys("nihaos{sp}an");
  expect("partial_then_san", prop("nova_qp_raw"), "san");
  reset(true); keys("nihaozho{sp}ng{ret}");
  expect("partial_then_zhong_raw", commits, "你好zhong");
  std::string sh_word = (reset(true), keys("sh{sp}"), commits);
  reset(true); keys("nihaosh{sp}{sp}");
  expect("partial_sh_twice", commits, "你好" + sh_word);
  reset(true); keys("zhongguosh{sp}{sp}");
  expect("partial_zhongguo_sh_twice", commits, "中国" + sh_word);

  // 2. 邮箱用户名（nova-windows#40）。
  const char* mails[][2] = { {"test123@example.com{ret}", "test123@example.com"}, {"abc123@qq.com{sp}", "abc123@qq.com"},
                             {"hello123@qq.com{ret}", "hello123@qq.com"}, {"abc0@qq.com{ret}", "abc0@qq.com"},
                             {"john.smith@qq.com{ret}", "john.smith@qq.com"}, {"first_last@qq.com{ret}", "first_last@qq.com"},
                             {"test1{sp}", "test1"}, {"hello.{sp}", "hello."} };
  for (auto& m : mails) { reset(true); keys(m[0]); expect(std::string("mail_") + m[0], commits, m[1]); }
  std::string want_test = fresh("test");
  reset(true); keys("test1{bs}");
  expect("mail_bs_digit_back_to_letters", state(), want_test);
  keys("{sp}");
  expect("mail_bs_digit_space_commits", commits, "test");
  reset(true); keys("test@{bs}");
  expect("mail_bs_at_back_to_letters", state(), want_test);
  // 没变的：数字有编号时选备选，中文后的 . 是中文句号，单个 a 后的 . 也是。
  reset(true); keys("nihao");
  std::string no_digit = input();
  keys("2");
  expect("digit_still_selects", input() == no_digit ? "unchanged" : (input().empty() && !commits.empty() ? "selected" : input()),
         "selected");
  reset(true); keys("nihao.");
  expect("chinese_period_unchanged", commits, "你好。");
  reset(true); keys("a.");
  expect("single_letter_period_unchanged", commits, "啊。");
  // 自然码。
  reset(false); keys("john.smith@qq.com{ret}");
  expect("zrm_mail_dot", commits, "john.smith@qq.com");
  reset(false); keys("nihk.");
  expect("zrm_chinese_period_unchanged", commits, "你好。");

  api->destroy_session(sid); api->finalize();
  if (failures) { std::printf("FAILED %d\n", failures); return 1; }
  std::printf("ALL raw input checks PASSED\n");
  return 0;
}
EOF
clang++ -std=c++17 -O2 "$T/t.cc" -I"$ROOT" -L"$FW" -lrime.1 -Wl,-rpath,"$FW" -o "$T/t"
(cd "$APP/Contents/MacOS" && "$T/t" "$T/shared" "$T/user" "$T/log") 2>/dev/null
