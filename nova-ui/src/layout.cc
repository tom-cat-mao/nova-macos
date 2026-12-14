// 候选面板的几何。这里只算要画什么、画在哪，不碰窗口。
// 逐行对应原来 macOS 的 NovaLayout.swift；注意浮点运算的顺序，改动要保持画面逐像素不变。
// 不许编译器把 a + b * c 融合成一条乘加指令：融合后末位和 Swift 原版差一点点，
// 画面逐像素不变要求这里的浮点结果和原来完全一致。
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
#include <algorithm>
#include <cmath>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "model.h"
#include "../include/nova_ui.h"

namespace {

constexpr double kCornerRadius = 10;
constexpr double kEdge = 10;
constexpr double kChipRadius = 6;
constexpr double kChipPadding = 8;
constexpr double kColumnGap = 12;
constexpr double kLinkHeight = 3;
constexpr double kBranchIndent = 6;
constexpr double kAltIndent = 16;
constexpr double kAltPadding = 6;
constexpr double kAltGap = 8;
constexpr double kBusGap = 5;
constexpr double kSpineOffset = 10;
constexpr double kBranchRadius = 4;
constexpr double kLabelGap = 4;
constexpr double kRowPadding = 6;
constexpr double kShareRow = 13;
constexpr double kAltSpacing = 3;
constexpr double kMaxAlts = 6;
constexpr double kBadgeGap = 2;
constexpr const char* kRefinedBadge = "\xE2\x9C\xA6";  // ✦

struct Rect {
  double x, y, w, h;
  double MinX() const { return x; }
  double MinY() const { return y; }
  double MaxX() const { return x + w; }
  double MaxY() const { return y + h; }
  double MidX() const { return x + w / 2; }
  double MidY() const { return y + h / 2; }
  Rect InsetBy(double dx, double dy) const { return {x + dx, y + dy, w - 2 * dx, h - 2 * dy}; }
  NovaUIRect C() const { return {x, y, w, h}; }
};

struct Style {
  double size;
  bool linear, show_share;
  // 主题里的形状，NovaUIStyle 里为 0 的取默认值（见 MakeStyle）。
  double card_radius, chip_radius, edge, chip_padding, column_gap, row_height, chip_height;
  double RowHeight() const { return std::ceil(size * row_height); }
  double ChipHeight() const { return std::ceil(size * chip_height); }
  double AltHeight() const { return std::ceil(size * row_height); }
  double ShareHeight() const { return show_share ? kShareRow : 0; }
  double AltRowHeight() const { return AltHeight() + (show_share ? kShareRow : kAltSpacing); }
};

Style MakeStyle(const NovaUIStyle& in) {
  auto pick = [](double value, double fallback) { return value > 0 ? value : fallback; };
  return {in.font_size, in.linear != 0, in.show_share != 0,
          pick(in.card_radius, kCornerRadius), pick(in.chip_radius, kChipRadius), pick(in.edge, kEdge),
          pick(in.chip_padding, kChipPadding), pick(in.column_gap, kColumnGap), pick(in.row_height, 1.5),
          pick(in.chip_height, 1.6)};
}

// 一排词块的竖向坐标。d 是离词块顶边的距离；往上长时整排上下翻转。
struct Tier {
  double top, height;
  bool upward;
  double Y(double distance) const { return upward ? top + height - distance : top + distance; }
  Rect R(double x, double distance, double width, double row_height) const {
    return {x, upward ? Y(distance) - row_height : Y(distance), width, row_height};
  }
};

struct AltCell {
  std::string label, text, share;
  bool has_share;
  double label_width, text_width, width;
};

struct Column {
  int index;
  const NovaUIBlock* block;
  std::string chip, share;
  bool has_share;
  bool refined;
  double chip_text_width;
  double badge_width;
  double chip_width;
  std::vector<AltCell> cells;
  int first_label;
};

class Layout {
 public:
  Layout(const NovaUIContent& content, const Style& style, NovaUIMeasureFn measure, void* user, double max_width,
         bool upward)
      : s_(style), measure_(measure), user_(user), upward_(upward), bottom_(style.edge) {
    // 只打了一个字母：没有词块也没有候选，只画字母行，和有词块时的字母行一样（不画卡片）。
    const bool letters_only = content.block_count == 0 && content.candidate_count == 0 && content.letters &&
                              *content.letters && !(content.preedit && *content.preedit);
    card_ = content.block_count == 0 && !letters_only;
    AddPreedit(content, max_width);
    if (letters_only) {
      AddLetters(content, max_width);
    } else if (content.block_count == 0) {
      AddCandidates(content, max_width);
    } else {
      // 字母行贴着输入的文字：面板在下方时放最上面，在上方时放最下面。
      if (!upward_) AddLetters(content, max_width);
      AddTree(content, max_width);
      if (upward_) AddLetters(content, max_width);
    }
    width_ = std::ceil(right_) + s_.edge;
    height_ = std::ceil(bottom_) + s_.edge;
  }

  double width_ = 0, height_ = 0;
  bool card_ = false;
  std::vector<NovaUIBox> links_, boxes_;
  std::vector<NovaUIPathSeg> path_;
  std::vector<NovaUIHit> hits_;
  struct RunStore {
    std::string text;
    NovaUIRun run;
  };
  std::vector<RunStore> runs_;

 private:
  Style s_;
  NovaUIMeasureFn measure_;
  void* user_;
  bool upward_;
  double bottom_;
  double right_ = 0;

  double Width(const std::string& text, NovaUIFont font) const { return measure_(text.c_str(), font, user_); }
  double Size(NovaUIFont font) const { return nova_ui_font_size(font, s_.size); }

  // 汉字的字面中心约在基线上方 0.38 em，让它落在行的正中。
  double Baseline(const Rect& rect, NovaUIFont font) const { return rect.MidY() + Size(font) * 0.38; }

  void AddRun(const std::string& text, NovaUIFont font, NovaUIColor color, double x, double baseline) {
    RunStore store;
    store.text = text;
    store.run = {nullptr, font, Size(font), color, -1, -1, color, x, baseline};
    runs_.push_back(std::move(store));
  }

  void AddBox(std::vector<NovaUIBox>& to, const Rect& rect, double radius, NovaUIColor color) {
    to.push_back({rect.C(), radius, color});
  }

  void AddHit(const Rect& rect, NovaUIActionKind action, int value) { hits_.push_back({rect.C(), action, value}); }

  void AddPreedit(const NovaUIContent& content, double max_width) {
    const std::string preedit = content.preedit ? content.preedit : "";
    if (preedit.empty()) return;
    const int length = nova::Utf16Length(preedit);
    const bool selected = content.sel_location >= 0 && content.sel_location + content.sel_length <= length;
    const double limit = max_width > 0 ? max_width - s_.edge * 2 : 0;
    const double full_w = Width(preedit, NOVA_FONT_BODY);
    if (limit <= 0 || full_w <= limit) {
      Rect rect = {s_.edge, bottom_, 0, s_.RowHeight()};
      RunStore store;
      store.text = preedit;
      store.run = {nullptr, NOVA_FONT_BODY, s_.size, selected ? NOVA_COLOR_DIM : NOVA_COLOR_PRIMARY, -1, -1,
                   NOVA_COLOR_PRIMARY, s_.edge, Baseline(rect, NOVA_FONT_BODY)};
      if (selected) {
        store.run.hl_start = content.sel_location;
        store.run.hl_end = content.sel_location + content.sel_length;
      }
      runs_.push_back(std::move(store));
      right_ = std::max(right_, s_.edge + full_w);
      bottom_ += s_.RowHeight();
      if (content.block_count > 0 || content.candidate_count > 0) bottom_ += 6;
      return;
    }

    // 超出可用宽度时按 UTF-8 字符折行，保持选区高亮范围准确。
    std::vector<std::string> lines;
    std::string cur;
    for (size_t i = 0; i < preedit.size();) {
      size_t n = 1;
      unsigned char c = static_cast<unsigned char>(preedit[i]);
      if (c >= 0xF0) n = 4; else if (c >= 0xE0) n = 3; else if (c >= 0xC0) n = 2;
      if (i + n > preedit.size()) n = preedit.size() - i;
      const std::string ch = preedit.substr(i, n);
      if (!cur.empty() && Width(cur + ch, NOVA_FONT_BODY) > limit) {
        lines.push_back(std::move(cur));
        cur = ch;
      } else {
        cur += ch;
      }
      i += n;
    }
    if (!cur.empty()) lines.push_back(std::move(cur));

    int utf16_pos = 0;
    const int sel_start = content.sel_location;
    const int sel_end = content.sel_location + content.sel_length;
    for (const std::string& line_text : lines) {
      const int line_len = nova::Utf16Length(line_text);
      Rect rect = {s_.edge, bottom_, 0, s_.RowHeight()};
      RunStore store;
      store.text = line_text;
      store.run = {nullptr, NOVA_FONT_BODY, s_.size, selected ? NOVA_COLOR_DIM : NOVA_COLOR_PRIMARY, -1, -1,
                   NOVA_COLOR_PRIMARY, s_.edge, Baseline(rect, NOVA_FONT_BODY)};
      if (selected) {
        const int hs = std::max(sel_start, utf16_pos) - utf16_pos;
        const int he = std::min(sel_end, utf16_pos + line_len) - utf16_pos;
        if (he > hs) {
          store.run.hl_start = hs;
          store.run.hl_end = he;
        }
      }
      runs_.push_back(std::move(store));
      right_ = std::max(right_, s_.edge + Width(line_text, NOVA_FONT_BODY));
      bottom_ += s_.RowHeight();
      utf16_pos += line_len;
    }
    if (content.block_count > 0 || content.candidate_count > 0) bottom_ += 6;
  }

  // 原始字母一行（超长时优先按音节边界折行）：每块的字母下面画一条和词块同色的线，焦点块是黄色；
  // 光标是一根黄色竖线。点一个字母，光标移到它前面。
  void AddLetters(const NovaUIContent& content, double max_width) {
    const std::string letters_text = content.letters ? content.letters : "";
    if (letters_text.empty()) return;
    if (upward_) bottom_ += 6;
    // 按 Unicode 字符拆（原始字母和拼音都是 ASCII）。
    std::vector<std::string> letters;
    for (size_t i = 0; i < letters_text.size();) {
      size_t n = 1;
      unsigned char c = static_cast<unsigned char>(letters_text[i]);
      if (c >= 0xF0) n = 4; else if (c >= 0xE0) n = 3; else if (c >= 0xC0) n = 2;
      letters.push_back(letters_text.substr(i, n));
      i += n;
    }
    const double width = std::ceil(Width("m", NOVA_FONT_LETTER));
    // 音节之间留半个字母宽的空隙（content.letter_breaks）。
    const double gap = std::ceil(width / 2);
    const int n = static_cast<int>(letters.size());
    std::vector<bool> break_before(n + 1, false);
    for (int i = 0; i < content.letter_break_count; i++) {
      const int at = content.letter_breaks[i];
      if (at > 0 && at < n && !break_before[at]) break_before[at] = true;
    }

    // 按 max_width 折行，优先在音节边界（break_before）换行；单个超长片段再按字符折行。
    struct LetterRow {
      int start = 0;
      int end = 0;
      double width = 0;
    };
    std::vector<LetterRow> rows;
    const bool do_wrap = max_width > 0;
    const double limit = do_wrap ? std::max(width, max_width - s_.edge * 2 - s_.chip_padding * 2) : 0;
    if (!do_wrap || n == 0) {
      rows.push_back({0, n, 0});
    } else {
      int cur_start = 0, cur_end = 0;
      double cur_w = 0;
      int chunk_start = 0;
      while (chunk_start < n) {
        int chunk_end = chunk_start + 1;
        while (chunk_end < n && !break_before[chunk_end]) chunk_end++;
        const double chunk_w = static_cast<double>(chunk_end - chunk_start) * width;
        if (cur_end > cur_start) {
          if (cur_w + gap + chunk_w <= limit) {
            cur_w += gap + chunk_w;
            cur_end = chunk_end;
            chunk_start = chunk_end;
            continue;
          }
          rows.push_back({cur_start, cur_end, cur_w});
          cur_start = chunk_start;
          cur_end = chunk_start;
          cur_w = 0;
        }
        if (chunk_w <= limit) {
          cur_start = chunk_start;
          cur_end = chunk_end;
          cur_w = chunk_w;
        } else {
          const int per_row = std::max(1, static_cast<int>(std::floor(limit / width)));
          int p = chunk_start;
          while (chunk_end - p > per_row) {
            rows.push_back({p, p + per_row, static_cast<double>(per_row) * width});
            p += per_row;
          }
          cur_start = p;
          cur_end = chunk_end;
          cur_w = static_cast<double>(chunk_end - p) * width;
        }
        chunk_start = chunk_end;
      }
      if (cur_end > cur_start) rows.push_back({cur_start, cur_end, cur_w});
    }

    std::vector<double> left(n + 1, s_.edge + s_.chip_padding);
    std::vector<int> row_of(n, 0);
    double max_row_w = 0;
    for (int r = 0; r < static_cast<int>(rows.size()); r++) {
      double x = s_.edge + s_.chip_padding;
      for (int i = rows[r].start; i < rows[r].end; i++) {
        if (i > rows[r].start && break_before[i]) x += gap;
        row_of[i] = r;
        left[i] = x;
        x += width;
      }
      rows[r].width = x - (s_.edge + s_.chip_padding);
      max_row_w = std::max(max_row_w, rows[r].width);
    }
    if (n > 0) left[n] = left[n - 1] + width;

    const double total_h = static_cast<double>(rows.size()) * s_.RowHeight();
    Rect box_rect = {s_.edge + s_.chip_padding, bottom_, max_row_w, total_h};
    // 字母是白色，铺一块深色底，在浅色窗口上也看得见。
    AddBox(boxes_, box_rect.InsetBy(-s_.chip_padding, 0), s_.chip_radius, NOVA_COLOR_ALT_FILL);
    std::set<int> covered;
    for (int i = 0; i < content.block_count; i++) {
      const int from = nova_ui_letter_position(&content, content.blocks[i].from);
      const int to = std::max(from, nova_ui_letter_position(&content, content.blocks[i].to));
      for (int p = from; p < to; p++) covered.insert(p);
    }
    for (int index = 0; index < n; index++) {
      const int r = row_of[index];
      const Rect row_rect = {s_.edge + s_.chip_padding, bottom_ + static_cast<double>(r) * s_.RowHeight(), max_row_w,
                             s_.RowHeight()};
      const double x = left[index];
      AddRun(letters[index], NOVA_FONT_LETTER, covered.count(index) ? NOVA_COLOR_PRIMARY : NOVA_COLOR_DIM, x,
             Baseline(row_rect, NOVA_FONT_LETTER));
      // 光标落在点的字母后面：焦点按光标前一个字母算。全拼按拼音字母放光标，可以落在音节中间。
      if (content.letter_map_count > 0) {
        AddHit({x, row_rect.MinY(), width, row_rect.h}, NOVA_ACTION_LETTER, index + 1);
      } else {
        AddHit({x, row_rect.MinY(), width, row_rect.h}, NOVA_ACTION_CURSOR,
               nova_ui_code_position(&content, index + 1));
      }
    }
    for (int i = 0; i < content.block_count; i++) {
      const NovaUIBlock& block = content.blocks[i];
      if (!(block.to > block.from)) continue;
      const int from = nova_ui_letter_position(&content, block.from), to = nova_ui_letter_position(&content, block.to);
      const int f = std::min(std::max(from, 0), n), t = std::min(std::max(to, f), n);
      if (t <= f) continue;
      const int first_r = row_of[f], last_r = row_of[t - 1];
      const NovaUIColor color = block.focused ? NOVA_COLOR_FOCUS : nova_ui_block_color(&block);
      for (int r = first_r; r <= last_r; r++) {
        const int seg_f = std::max(f, rows[r].start);
        const int seg_t = std::min(t, rows[r].end);
        if (seg_t <= seg_f) continue;
        const double x = left[seg_f];
        // 线从块的第一个字母左边画到最后一个字母右边，盖住块里的音节空隙。
        const double span = left[seg_t - 1] + width - x;
        const double row_max_y = bottom_ + static_cast<double>(r + 1) * s_.RowHeight();
        AddBox(boxes_, {x + 1, row_max_y - 5, span - 2, 2}, 0, color);
      }
    }
    const int cursor_raw = content.has_letter_cursor && content.letter_map_count > 0
                               ? content.letter_cursor
                               : nova_ui_letter_position(&content, content.cursor);
    const int cursor_letter = std::min(std::max(cursor_raw, 0), n);
    int cursor_row = 0;
    double cursor_x = s_.edge + s_.chip_padding;
    if (n > 0) {
      if (cursor_letter == n) {
        cursor_row = row_of[n - 1];
        cursor_x = left[n - 1] + width;
      } else if (cursor_letter == 0) {
        cursor_row = 0;
        cursor_x = left[0];
      } else {
        cursor_row = row_of[cursor_letter];
        // 光标落在同行音节空隙上时画在空隙正中。
        if (cursor_row == row_of[cursor_letter - 1] && break_before[cursor_letter]) {
          cursor_x = (left[cursor_letter - 1] + width + left[cursor_letter]) / 2;
        } else {
          cursor_x = left[cursor_letter];
        }
      }
    }
    const double cursor_top = bottom_ + static_cast<double>(cursor_row) * s_.RowHeight();
    AddBox(boxes_, {cursor_x - 1, cursor_top + 3, 2, s_.RowHeight() - 6}, 1, NOVA_COLOR_FOCUS);
    right_ = std::max(right_, box_rect.MaxX() + s_.chip_padding);
    bottom_ += total_h;
    if (!upward_) bottom_ += 6;
  }

  AltCell MakeAlt(const NovaUIChoice& choice, int number) const {
    AltCell cell;
    cell.label = std::to_string(number);
    cell.text = choice.text ? choice.text : "";
    cell.has_share = s_.show_share && choice.has_share;
    if (cell.has_share) cell.share = std::to_string(choice.share);
    cell.label_width = Width(cell.label, NOVA_FONT_LABEL);
    cell.text_width = Width(cell.text, NOVA_FONT_BODY);
    cell.width = kAltPadding * 2 + std::ceil(cell.label_width) + kLabelGap + std::ceil(cell.text_width);
    return cell;
  }

  Column Measure(const NovaUIBlock& block, int index, int first_label, bool shows) const {
    Column column;
    column.index = index;
    column.block = &block;
    column.chip = block.word.text ? block.word.text : "";
    column.refined = block.refined != 0;
    column.chip_text_width = std::ceil(Width(column.chip, NOVA_FONT_BODY));
    column.badge_width = column.refined ? std::ceil(Width(kRefinedBadge, NOVA_FONT_LABEL)) : 0;
    column.chip_width = column.chip_text_width + s_.chip_padding * 2 +
                        (column.refined ? kBadgeGap + column.badge_width : 0);
    if (shows) {
      for (int i = 0; i < block.alt_count; i++) column.cells.push_back(MakeAlt(block.alts[i], first_label + i));
    }
    column.has_share = s_.show_share && block.word.has_share;
    if (column.has_share) column.share = std::to_string(block.word.share);
    column.first_label = first_label;
    return column;
  }

  // 词块只按自身宽度排在一条连线上，放不下时另起一排。
  void AddTree(const NovaUIContent& content, double max_width) {
    const double limit = max_width - s_.edge * 2;
    std::vector<std::vector<Column>> tiers;
    double tier_width = 0;
    bool has_focus = false;
    for (int i = 0; i < content.block_count; i++) has_focus = has_focus || content.blocks[i].focused;
    int label = 1;
    for (int index = 0; index < content.block_count; index++) {
      const NovaUIBlock& block = content.blocks[index];
      const bool shows = has_focus ? block.focused : block.overview;
      Column column = Measure(block, index, has_focus ? 1 : label, shows);
      if (shows && !has_focus) label += block.alt_count;
      if (tiers.empty() || tier_width + column.chip_width > limit) {
        tiers.emplace_back();
        tier_width = 0;
      }
      tier_width += column.chip_width + s_.column_gap;
      tiers.back().push_back(std::move(column));
    }
    for (size_t i = 0; i < tiers.size(); i++) {
      if (i > 0) bottom_ += 8;
      AddTier(tiers[i]);
    }
  }

  void AddTier(const std::vector<Column>& columns) {
    size_t depth = 0;
    for (const Column& c : columns) depth = std::max(depth, c.cells.size());
    const double alts_height = depth > 0 ? kBusGap + static_cast<double>(depth) * s_.AltRowHeight() : 0;
    const Tier tier = {bottom_, s_.ChipHeight() + s_.ShareHeight() + alts_height, upward_};
    double x = s_.edge;
    bool has_previous = false;
    double previous_end = 0;
    double alt_floor = 0;
    for (const Column& column : columns) {
      if (has_previous) {
        // 连线伸进两边的词块下面，避开圆角处的缝。
        const Rect chip = tier.R(0, 0, 0, s_.ChipHeight());
        AddBox(links_, {previous_end - 2, chip.MidY() - kLinkHeight / 2, x - previous_end + 4, kLinkHeight}, 0,
               nova_ui_block_color(column.block));
      }
      AddChip(column, x, tier);
      AddAlternatives(column, x, tier, depth, &alt_floor);
      has_previous = true;
      previous_end = x + column.chip_width;
      right_ = std::max(right_, x + column.chip_width);
      x += column.chip_width + s_.column_gap;
    }
    bottom_ = tier.top + tier.height;
  }

  void AddChip(const Column& column, double x, const Tier& tier) {
    const Rect rect = tier.R(x, 0, column.chip_width, s_.ChipHeight());
    // 焦点块换底色，不用描边。
    AddBox(boxes_, rect, s_.chip_radius, column.block->focused ? NOVA_COLOR_FOCUS : nova_ui_block_color(column.block));
    AddHit(rect, NOVA_ACTION_FOCUS, column.index);
    const NovaUIColor chip_text_color = column.block->focused ? NOVA_COLOR_BLACK : NOVA_COLOR_CHIP_TEXT;
    AddRun(column.chip, NOVA_FONT_BODY, chip_text_color,
           x + s_.chip_padding, Baseline(rect, NOVA_FONT_BODY));
    if (column.refined) {
      AddRun(kRefinedBadge, NOVA_FONT_LABEL, chip_text_color,
             x + s_.chip_padding + column.chip_text_width + kBadgeGap, Baseline(rect, NOVA_FONT_LABEL));
    }
    if (column.has_share) {
      const Rect row = tier.R(x, s_.ChipHeight(), column.chip_width, s_.ShareHeight());
      AddRun(column.share, NOVA_FONT_SHARE, NOVA_COLOR_SHARE,
             x + (column.chip_width - std::ceil(Width(column.share, NOVA_FONT_SHARE))) / 2, Baseline(row, NOVA_FONT_SHARE));
    }
  }

  void Move(double x, double y) { path_.push_back({NOVA_PATH_MOVE, x, y, 0, 0, 0, 0}); }
  void Line(double x, double y) { path_.push_back({NOVA_PATH_LINE, x, y, 0, 0, 0, 0}); }
  void Curve(double x, double y, double c1x, double c1y, double c2x, double c2y) {
    path_.push_back({NOVA_PATH_CURVE, x, y, c1x, c1y, c2x, c2y});
  }

  // 备选放不下时往右让，用一条横线接回词块。
  // 面板在光标上方时备选往上长，但编号仍从上往下读：1 在最上面，各列的 1 对齐在同一排。
  void AddAlternatives(const Column& column, double x, const Tier& tier, size_t depth, double* alt_floor) {
    if (column.cells.empty()) return;
    auto slot = [&](size_t row) { return tier.upward ? depth - 1 - row : row; };
    const double cell_x = std::max(x + kAltIndent, *alt_floor);
    double width = 0;
    for (const AltCell& c : column.cells) width = std::max(width, c.width);
    const double spine = cell_x - kSpineOffset;
    const double first_row = s_.ChipHeight() + s_.ShareHeight() + kBusGap;
    const double bus = tier.Y(first_row - kBusGap / 2);
    Move(x + kBranchIndent, tier.Y(s_.ChipHeight()));
    Line(x + kBranchIndent, bus);
    Line(spine, bus);
    for (size_t row = 0; row < column.cells.size(); row++) {
      const AltCell& cell = column.cells[row];
      const double distance = first_row + static_cast<double>(slot(row)) * s_.AltRowHeight();
      const Rect rect = tier.R(cell_x, distance, width, s_.AltHeight());
      AddBranch(spine, bus, cell_x, rect.MidY());
      // ↓/↑ 换上的那一项铺蓝色，和普通列表的高亮一样。
      AddBox(boxes_, rect, 5,
             column.block->has_current && column.block->current == static_cast<int>(row) + 1 ? NOVA_COLOR_BLUE : NOVA_COLOR_ALT_FILL);
      AddHit(rect, NOVA_ACTION_PIN, column.first_label + static_cast<int>(row));
      const double line = Baseline(rect, NOVA_FONT_BODY);
      double cursor = cell_x + kAltPadding;
      AddRun(cell.label, NOVA_FONT_LABEL, NOVA_COLOR_DIM, cursor, line);
      cursor += std::ceil(cell.label_width) + kLabelGap;
      AddRun(cell.text, NOVA_FONT_BODY, NOVA_COLOR_PRIMARY, cursor, line);
      if (cell.has_share) {
        const Rect share_rect = tier.R(cell_x, distance + s_.AltHeight(), width, s_.ShareHeight());
        AddRun(cell.share, NOVA_FONT_SHARE, NOVA_COLOR_SHARE,
               rect.MidX() - std::ceil(Width(cell.share, NOVA_FONT_SHARE)) / 2, Baseline(share_rect, NOVA_FONT_SHARE));
      }
    }
    // 分页时在最后一个备选右边标出页码，-/= 或 ,/. 翻页。
    const std::string page = column.block->page ? column.block->page : "";
    if (!page.empty()) {
      const Rect rect = tier.R(cell_x, first_row + static_cast<double>(slot(column.cells.size() - 1)) * s_.AltRowHeight(), width, s_.AltHeight());
      const std::string text = "\xE2\x80\xB9 " + page + " \xE2\x80\xBA";  // ‹ 页码 ›
      AddRun(text, NOVA_FONT_LABEL, NOVA_COLOR_DIM, cell_x + width + kAltGap, Baseline(rect, NOVA_FONT_LABEL));
      right_ = std::max(right_, cell_x + width + kAltGap + std::ceil(Width(text, NOVA_FONT_LABEL)));
    }
    right_ = std::max(right_, cell_x + width);
    *alt_floor = cell_x + width + kAltGap;
  }

  void AddBranch(double spine, double from, double end_x, double y) {
    const double radius = std::min(kBranchRadius, end_x - spine);
    Move(spine, from);
    Line(spine, y > from ? y - radius : y + radius);
    Curve(spine + radius, y, spine, y, spine, y);
    Line(end_x, y);
  }

  // 普通候选列表：竖排或横排，高亮的一项铺底色。
  void AddCandidates(const NovaUIContent& content, double max_width) {
    struct Entry {
      std::string label, text, comment;
      double label_width, text_width, comment_width, width;
    };
    std::vector<Entry> entries;
    for (int i = 0; i < content.candidate_count; i++) {
      const NovaUICandidate& c = content.candidates[i];
      Entry e;
      e.label = c.label ? c.label : "";
      e.text = c.text ? c.text : "";
      e.comment = c.comment ? c.comment : "";
      e.label_width = Width(e.label, NOVA_FONT_LABEL);
      e.text_width = Width(e.text, NOVA_FONT_BODY);
      e.comment_width = Width(e.comment, NOVA_FONT_LABEL);
      double width = kRowPadding * 2 + std::ceil(e.text_width);
      width += e.label.empty() ? 0 : std::ceil(e.label_width) + kLabelGap;
      width += e.comment.empty() ? 0 : std::ceil(e.comment_width) + kLabelGap;
      e.width = width;
      entries.push_back(std::move(e));
    }
    bool has_uniform = false;
    double uniform = 0;
    if (!s_.linear && !entries.empty()) {
      has_uniform = true;
      uniform = entries[0].width;
      for (const Entry& e : entries) uniform = std::max(uniform, e.width);
    }
    double x = s_.edge;
    const double limit = max_width - s_.edge;
    double row_top = bottom_;
    for (size_t index = 0; index < entries.size(); index++) {
      const Entry& entry = entries[index];
      const double width = has_uniform ? uniform : entry.width;
      if (x > s_.edge && x + width > limit) {
        x = s_.edge;
        row_top += s_.RowHeight();
      }
      const Rect rect = {x, row_top, width, s_.RowHeight()};
      if (static_cast<int>(index) == content.highlighted) AddBox(boxes_, rect, s_.chip_radius, NOVA_COLOR_BLUE);
      AddHit(rect, NOVA_ACTION_SELECT, static_cast<int>(index));
      const double line = Baseline(rect, NOVA_FONT_BODY);
      double cursor = x + kRowPadding;
      if (!entry.label.empty()) {
        AddRun(entry.label, NOVA_FONT_LABEL, NOVA_COLOR_DIM, cursor, line);
        cursor += std::ceil(entry.label_width) + kLabelGap;
      }
      if (!entry.text.empty()) {
        // 高亮项的底色是蓝块，字用词块上的字色。
        AddRun(entry.text, NOVA_FONT_BODY,
               static_cast<int>(index) == content.highlighted ? NOVA_COLOR_CHIP_TEXT : NOVA_COLOR_PRIMARY, cursor, line);
        cursor += std::ceil(entry.text_width) + kLabelGap;
      }
      if (!entry.comment.empty()) {
        AddRun(entry.comment, NOVA_FONT_LABEL, NOVA_COLOR_DIM, cursor, line);
        cursor += std::ceil(entry.comment_width) + kLabelGap;
      }
      right_ = std::max(right_, x + width);
      if (s_.linear) {
        x += width;
      } else {
        row_top += s_.RowHeight();
      }
    }
    bottom_ = s_.linear || entries.empty() ? row_top + (entries.empty() ? 0 : s_.RowHeight()) : row_top;
  }
};

}  // namespace

struct NovaUILayout {
  std::unique_ptr<Layout> layout;
  std::vector<NovaUIRun> runs;
  NovaUILayoutView view;
};

NovaUILayout* nova_ui_layout_create(const NovaUIContent* content, const NovaUIStyle* style, NovaUIMeasureFn measure,
                                    void* user, double max_width, int upward) {
  auto* out = new NovaUILayout();
  const Style s = MakeStyle(*style);
  out->layout.reset(new Layout(*content, s, measure, user, max_width, upward != 0));
  Layout& l = *out->layout;
  for (auto& store : l.runs_) {
    store.run.text = store.text.c_str();
    out->runs.push_back(store.run);
  }
  NovaUILayoutView& v = out->view;
  v.width = l.width_;
  v.height = l.height_;
  v.card = l.card_;
  v.links = l.links_.data();
  v.link_count = static_cast<int>(l.links_.size());
  v.path = l.path_.data();
  v.path_count = static_cast<int>(l.path_.size());
  v.boxes = l.boxes_.data();
  v.box_count = static_cast<int>(l.boxes_.size());
  v.runs = out->runs.data();
  v.run_count = static_cast<int>(out->runs.size());
  v.hits = l.hits_.data();
  v.hit_count = static_cast<int>(l.hits_.size());
  return out;
}

const NovaUILayoutView* nova_ui_layout_view(const NovaUILayout* layout) { return &layout->view; }

void nova_ui_layout_free(NovaUILayout* layout) { delete layout; }

// 词块加满备选的高度，用来判断光标下方放不放得下。
double nova_ui_full_height(const NovaUIStyle* style) {
  const Style s = MakeStyle(*style);
  return s.edge * 2 + s.ChipHeight() + s.ShareHeight() + kBusGap + kMaxAlts * s.AltRowHeight();
}

double nova_ui_corner_radius(void) { return kCornerRadius; }
double nova_ui_edge(void) { return kEdge; }

double nova_ui_style_corner_radius(const NovaUIStyle* style) { return MakeStyle(*style).card_radius; }
double nova_ui_style_edge(const NovaUIStyle* style) { return MakeStyle(*style).edge; }
