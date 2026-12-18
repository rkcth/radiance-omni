/*
 * OMNI-ONLY — DO NOT UPSTREAM
 *
 * verify_musicxml.cpp — Deterministic XML well-formedness + MusicXML 4.0
 * element-order and exact rational measure beat-sum validator.
 */
#include "verify_musicxml.hpp"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

namespace coproc::verify_detail {
namespace {

bool is_name_start(unsigned char c) noexcept {
  return std::isalpha(c) || c == '_' || c == ':';
}
bool is_name_char(unsigned char c) noexcept {
  return std::isalnum(c) || c == '_' || c == '-' || c == '.' || c == ':';
}

int attributes_child_rank(std::string_view tag) noexcept {
  // MusicXML 4.0 XSD sequence for <attributes>:
  // footnote -> level -> divisions -> key -> time -> staves -> part-symbol ->
  // instruments -> clef -> staff-details -> transpose -> for-part -> directive -> measure-style
  static constexpr std::string_view kOrder[] = {
      "footnote", "level", "divisions", "key", "time", "staves",
      "part-symbol", "instruments", "clef", "staff-details",
      "transpose", "for-part", "directive", "measure-style"};
  for (size_t i = 0; i < sizeof(kOrder) / sizeof(kOrder[0]); ++i) {
    if (tag == kOrder[i]) return static_cast<int>(i);
  }
  return -1;
}

int note_child_rank(std::string_view tag) noexcept {
  // MusicXML 4.0 XSD sequence for <note>:
  static constexpr std::string_view kOrder[] = {
      "grace", "cue", "chord", "pitch", "unpitched", "rest", "duration",
      "tie", "instrument", "footnote", "level", "voice", "type", "dot",
      "accidental", "time-modification", "stem", "notehead", "notehead-text",
      "staff", "beam", "notations", "lyric", "play", "listen"};
  for (size_t i = 0; i < sizeof(kOrder) / sizeof(kOrder[0]); ++i) {
    if (tag == kOrder[i]) return static_cast<int>(i);
  }
  return -1;
}

bool parse_int64_strict(std::string_view s, int64_t& out) {
  size_t b = 0, e = s.size();
  while (b < e && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
  while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
  if (b >= e) return false;
  bool neg = false;
  if (s[b] == '-') {
    neg = true;
    ++b;
  } else if (s[b] == '+') {
    ++b;
  }
  if (b >= e || (e - b) > 12) return false;
  int64_t v = 0;
  for (size_t i = b; i < e; ++i) {
    if (!std::isdigit(static_cast<unsigned char>(s[i]))) return false;
    v = v * 10 + (s[i] - '0');
  }
  out = neg ? -v : v;
  return true;
}

struct OpenElem {
  std::string name;
  size_t line = 1;
  size_t col = 1;
  std::unordered_map<std::string, std::string> attrs;
  std::string text;
  int last_child_rank = -1;
  std::string last_child_name;
};

struct MeasureState {
  bool active = false;
  std::string number;
  size_t start_line = 1;
  bool implicit = false;
  bool has_note_or_rest = false;
  int64_t cursor = 0;
  int64_t max_pos = 0;
  int64_t last_note_dur = 0;
  int64_t pending_unvoiced_forward = 0;
  std::string last_voice;
  std::map<std::string, int64_t> voice_dur;
};

struct NoteState {
  bool active = false;
  bool is_chord = false;
  bool is_grace = false;
  bool has_duration = false;
  int64_t duration = 0;
  std::string voice = "1";
};

} // namespace

VerifyReport verify_musicxml(std::string_view xml,
                             bool require_musicxml,
                             size_t max_diags,
                             text_detail::Exec& exec) {
  VerifyReport rep;
  size_t i = 0;
  size_t line = 1;
  size_t col = 1;

  auto advance = [&](size_t n = 1) {
    for (size_t k = 0; k < n && i < xml.size(); ++k) {
      if (xml[i] == '\n') {
        ++line;
        col = 1;
      } else {
        ++col;
      }
      ++i;
    }
  };

  std::vector<OpenElem> stack;
  std::string root_tag;
  size_t elem_count = 0;

  // MusicXML 4.0 semantic state.
  bool is_mxml = require_musicxml;
  bool seen_part_list = false;
  bool seen_part = false;
  std::set<std::string> declared_parts;
  std::string cur_part_id;
  int64_t cur_divisions = 0;
  int64_t cur_beats = 0;
  int64_t cur_beat_type = 0;
  size_t measure_count = 0;
  MeasureState mstate;
  NoteState nstate;
  bool in_backup = false;
  bool in_forward = false;
  int64_t bf_duration = 0;
  bool bf_has_voice = false;
  std::string bf_voice;

  auto flush_unvoiced_forward = [&]() {
    if (mstate.pending_unvoiced_forward > 0 && !mstate.last_voice.empty()) {
      mstate.voice_dur[mstate.last_voice] += mstate.pending_unvoiced_forward;
      mstate.pending_unvoiced_forward = 0;
    }
  };

  auto check_measure_end = [&]() {
    if (!mstate.active) return;
    flush_unvoiced_forward();
    if (mstate.has_note_or_rest && cur_divisions > 0 && cur_beats > 0 && cur_beat_type > 0) {
      // Expected measure duration in divisions:
      // expected = beats * (4 / beat_type) * divisions => expected * beat_type == beats * 4 * divisions
      const int64_t rhs = cur_beats * 4 * cur_divisions;
      for (const auto& [voice, dur] : mstate.voice_dur) {
        const int64_t lhs = dur * cur_beat_type;
        if (mstate.implicit) {
          if (lhs > rhs) {
            add_diag(rep.errors, max_diags, mstate.start_line, 1,
                     "measure " + mstate.number + " voice " + voice +
                         " exceeds pickup capacity (" + std::to_string(dur) + " div vs " +
                         std::to_string(cur_beats) + "/" + std::to_string(cur_beat_type) + ")");
          }
        } else if (lhs != rhs) {
          add_diag(rep.errors, max_diags, mstate.start_line, 1,
                   "measure " + mstate.number + " voice " + voice +
                       " beat-sum mismatch: got " + std::to_string(dur) +
                       " div, expected " + std::to_string(rhs / cur_beat_type) +
                       " div for " + std::to_string(cur_beats) + "/" +
                       std::to_string(cur_beat_type) + " (divisions=" +
                       std::to_string(cur_divisions) + ")");
        }
      }
    }
    mstate = MeasureState{};
  };

  auto on_open_elem = [&](OpenElem& el, bool self_closing) {
    ++elem_count;
    if (stack.empty()) {
      if (root_tag.empty()) {
        root_tag = el.name;
        if (root_tag == "score-partwise" || root_tag == "score-timewise") {
          is_mxml = true;
        } else if (require_musicxml) {
          add_diag(rep.errors, max_diags, el.line, el.col,
                   "MusicXML root must be <score-partwise> or <score-timewise>, got <" +
                       root_tag + ">");
        }
      } else {
        add_diag(rep.errors, max_diags, el.line, el.col,
                 "multiple root elements (<" + el.name + ">)");
      }
    }

    if (is_mxml) {
      // Check element ordering within parent.
      if (!stack.empty()) {
        OpenElem& parent = stack.back();
        if (parent.name == "score-partwise") {
          if (el.name == "part-list") {
            if (seen_part) {
              add_diag(rep.errors, max_diags, el.line, el.col,
                       "MusicXML element order: <part-list> must appear before <part>");
            }
            seen_part_list = true;
          } else if (el.name == "part") {
            if (!seen_part_list) {
              add_diag(rep.errors, max_diags, el.line, el.col,
                       "MusicXML element order: <part> appears before <part-list>");
            }
            seen_part = true;
          }
        } else if (parent.name == "attributes") {
          int rank = attributes_child_rank(el.name);
          if (rank >= 0) {
            if (rank < parent.last_child_rank) {
              add_diag(rep.errors, max_diags, el.line, el.col,
                       "MusicXML <attributes> order violation: <" + el.name +
                           "> cannot follow <" + parent.last_child_name + ">");
            }
            if (rank >= parent.last_child_rank) {
              parent.last_child_rank = rank;
              parent.last_child_name = el.name;
            }
          }
        } else if (parent.name == "note") {
          int rank = note_child_rank(el.name);
          if (rank >= 0) {
            if (rank < parent.last_child_rank) {
              add_diag(rep.errors, max_diags, el.line, el.col,
                       "MusicXML <note> order violation: <" + el.name +
                           "> cannot follow <" + parent.last_child_name + ">");
            }
            if (rank >= parent.last_child_rank) {
              parent.last_child_rank = rank;
              parent.last_child_name = el.name;
            }
          }
        }
      }

      if (el.name == "score-part") {
        auto it = el.attrs.find("id");
        if (it == el.attrs.end() || it->second.empty()) {
          add_diag(rep.errors, max_diags, el.line, el.col, "<score-part> missing required id attribute");
        } else {
          declared_parts.insert(it->second);
        }
      } else if (el.name == "part" && !stack.empty() && stack.back().name == "score-partwise") {
        auto it = el.attrs.find("id");
        if (it == el.attrs.end() || it->second.empty()) {
          add_diag(rep.errors, max_diags, el.line, el.col, "<part> missing required id attribute");
          cur_part_id.clear();
        } else {
          cur_part_id = it->second;
          if (!declared_parts.empty() && declared_parts.count(cur_part_id) == 0) {
            add_diag(rep.errors, max_diags, el.line, el.col,
                     "<part id=\"" + cur_part_id + "\"> not declared in <part-list>");
          }
        }
        cur_divisions = 0;
        cur_beats = 0;
        cur_beat_type = 0;
      } else if (el.name == "measure") {
        ++measure_count;
        mstate = MeasureState{};
        mstate.active = true;
        mstate.start_line = el.line;
        auto num_it = el.attrs.find("number");
        mstate.number = (num_it != el.attrs.end()) ? num_it->second : std::to_string(measure_count);
        auto imp_it = el.attrs.find("implicit");
        mstate.implicit = (imp_it != el.attrs.end() && imp_it->second == "yes");
      } else if (el.name == "note" && mstate.active) {
        nstate = NoteState{};
        nstate.active = true;
      } else if (nstate.active && el.name == "chord") {
        nstate.is_chord = true;
      } else if (nstate.active && el.name == "grace") {
        nstate.is_grace = true;
      } else if (el.name == "backup" && mstate.active) {
        in_backup = true;
        bf_duration = 0;
        bf_has_voice = false;
        bf_voice.clear();
      } else if (el.name == "forward" && mstate.active) {
        in_forward = true;
        bf_duration = 0;
        bf_has_voice = false;
        bf_voice.clear();
      }
    }

    if (self_closing) {
      if (is_mxml && el.name == "measure") check_measure_end();
    } else {
      stack.push_back(std::move(el));
    }
  };

  auto on_close_elem = [&](const OpenElem& el) {
    if (!is_mxml) return;
    if (el.name == "divisions") {
      int64_t v = 0;
      if (!parse_int64_strict(el.text, v) || v <= 0) {
        add_diag(rep.errors, max_diags, el.line, el.col, "<divisions> must be a positive integer");
      } else {
        cur_divisions = v;
      }
    } else if (el.name == "beats" && !stack.empty() && stack.back().name == "time") {
      int64_t v = 0;
      if (!parse_int64_strict(el.text, v) || v <= 0) {
        add_diag(rep.errors, max_diags, el.line, el.col, "<beats> must be a positive integer");
      } else {
        cur_beats = v;
      }
    } else if (el.name == "beat-type" && !stack.empty() && stack.back().name == "time") {
      int64_t v = 0;
      if (!parse_int64_strict(el.text, v) || v <= 0 || (v & (v - 1)) != 0) {
        add_diag(rep.errors, max_diags, el.line, el.col,
                 "<beat-type> must be a positive power of two");
      } else {
        cur_beat_type = v;
      }
    } else if (el.name == "duration") {
      int64_t v = 0;
      if (!parse_int64_strict(el.text, v) || v < 0) {
        add_diag(rep.errors, max_diags, el.line, el.col, "<duration> must be a non-negative integer");
      } else if (nstate.active) {
        nstate.has_duration = true;
        nstate.duration = v;
      } else if (in_backup || in_forward) {
        bf_duration = v;
      }
    } else if (el.name == "voice" && (nstate.active || in_forward)) {
      std::string v;
      for (char c : el.text) {
        if (!std::isspace(static_cast<unsigned char>(c))) v.push_back(c);
      }
      if (!v.empty()) {
        if (nstate.active) {
          nstate.voice = std::move(v);
        } else if (in_forward) {
          bf_voice = std::move(v);
          bf_has_voice = true;
        }
      }
    } else if (el.name == "note" && nstate.active) {
      if (!nstate.is_grace) {
        if (!nstate.has_duration) {
          add_diag(rep.errors, max_diags, el.line, el.col, "non-grace <note> missing <duration>");
        } else if (!nstate.is_chord) {
          mstate.has_note_or_rest = true;
          if (mstate.pending_unvoiced_forward > 0) {
            mstate.voice_dur[nstate.voice] += mstate.pending_unvoiced_forward;
            mstate.pending_unvoiced_forward = 0;
          }
          mstate.voice_dur[nstate.voice] += nstate.duration;
          mstate.last_voice = nstate.voice;
          mstate.cursor += nstate.duration;
          mstate.last_note_dur = nstate.duration;
          if (mstate.cursor > mstate.max_pos) mstate.max_pos = mstate.cursor;
        }
      }
      nstate = NoteState{};
    } else if (el.name == "backup" && in_backup) {
      flush_unvoiced_forward();
      mstate.pending_unvoiced_forward = 0;
      mstate.last_voice.clear();
      mstate.cursor = std::max<int64_t>(0, mstate.cursor - bf_duration);
      in_backup = false;
    } else if (el.name == "forward" && in_forward) {
      mstate.cursor += bf_duration;
      if (mstate.cursor > mstate.max_pos) mstate.max_pos = mstate.cursor;
      if (bf_duration > 0) {
        if (bf_has_voice) {
          mstate.voice_dur[bf_voice] += bf_duration;
          mstate.last_voice = bf_voice;
        } else {
          mstate.pending_unvoiced_forward += bf_duration;
        }
      }
      in_forward = false;
      bf_has_voice = false;
      bf_voice.clear();
    } else if (el.name == "measure" && mstate.active) {
      check_measure_end();
    }
  };

  while (i < xml.size()) {
    ErrorCode ec = text_detail::checkpoint(exec, 1);
    if (ec != ErrorCode::Ok) {
      rep.abort_code = ec;
      return rep;
    }

    if (xml[i] != '<') {
      size_t start = i;
      while (i < xml.size() && xml[i] != '<') advance();
      if (!stack.empty() && stack.back().text.size() < 256) {
        stack.back().text.append(xml.substr(start, i - start));
      }
      continue;
    }

    const size_t tag_line = line;
    const size_t tag_col = col;
    if (xml.substr(i, 4) == "<!--") {
      advance(4);
      size_t end_c = xml.find("-->", i);
      if (end_c == std::string_view::npos) {
        add_diag(rep.errors, max_diags, tag_line, tag_col, "unterminated XML comment");
        break;
      }
      advance((end_c - i) + 3);
      continue;
    }
    if (xml.substr(i, 9) == "<![CDATA[") {
      advance(9);
      size_t end_c = xml.find("]]>", i);
      if (end_c == std::string_view::npos) {
        add_diag(rep.errors, max_diags, tag_line, tag_col, "unterminated CDATA section");
        break;
      }
      advance((end_c - i) + 3);
      continue;
    }
    if (xml.substr(i, 2) == "<?") {
      advance(2);
      size_t end_pi = xml.find("?>", i);
      if (end_pi == std::string_view::npos) {
        add_diag(rep.errors, max_diags, tag_line, tag_col, "unterminated processing instruction");
        break;
      }
      advance((end_pi - i) + 2);
      continue;
    }
    if (xml.substr(i, 2) == "<!") {
      // DOCTYPE or entity decl — skip balanced angle brackets.
      advance(2);
      int depth = 1;
      while (i < xml.size() && depth > 0) {
        if (xml[i] == '<') ++depth;
        else if (xml[i] == '>') --depth;
        advance();
      }
      if (depth != 0) {
        add_diag(rep.errors, max_diags, tag_line, tag_col, "unterminated <! declaration");
        break;
      }
      continue;
    }

    // Closing tag `</name>`
    if (xml.substr(i, 2) == "</") {
      advance(2);
      size_t nb = i;
      while (i < xml.size() && is_name_char(static_cast<unsigned char>(xml[i]))) advance();
      std::string cname(xml.substr(nb, i - nb));
      while (i < xml.size() && std::isspace(static_cast<unsigned char>(xml[i]))) advance();
      if (i >= xml.size() || xml[i] != '>') {
        add_diag(rep.errors, max_diags, tag_line, tag_col, "malformed closing tag </" + cname);
        break;
      }
      advance(); // '>'
      if (stack.empty()) {
        add_diag(rep.errors, max_diags, tag_line, tag_col, "unexpected closing tag </" + cname + ">");
      } else if (stack.back().name != cname) {
        add_diag(rep.errors, max_diags, tag_line, tag_col,
                 "mismatched closing tag </" + cname + ">, expected </" + stack.back().name + ">");
        // Attempt recovery if matching tag exists higher on stack.
        for (size_t k = stack.size(); k-- > 0;) {
          if (stack[k].name == cname) {
            while (stack.size() > k) {
              OpenElem popped = std::move(stack.back());
              stack.pop_back();
              on_close_elem(popped);
            }
            break;
          }
        }
      } else {
        OpenElem popped = std::move(stack.back());
        stack.pop_back();
        on_close_elem(popped);
      }
      continue;
    }

    // Opening tag `<name ...>`
    advance(); // '<'
    if (i >= xml.size() || !is_name_start(static_cast<unsigned char>(xml[i]))) {
      add_diag(rep.errors, max_diags, tag_line, tag_col, "invalid XML tag start");
      break;
    }
    size_t nb = i;
    while (i < xml.size() && is_name_char(static_cast<unsigned char>(xml[i]))) advance();
    OpenElem el;
    el.name = std::string(xml.substr(nb, i - nb));
    el.line = tag_line;
    el.col = tag_col;

    bool self_closing = false;
    bool tag_ok = true;
    while (i < xml.size()) {
      while (i < xml.size() && std::isspace(static_cast<unsigned char>(xml[i]))) advance();
      if (i >= xml.size()) {
        add_diag(rep.errors, max_diags, tag_line, tag_col, "unterminated opening tag <" + el.name);
        tag_ok = false;
        break;
      }
      if (xml[i] == '>') {
        advance();
        break;
      }
      if (xml.substr(i, 2) == "/>") {
        advance(2);
        self_closing = true;
        break;
      }
      if (!is_name_start(static_cast<unsigned char>(xml[i]))) {
        add_diag(rep.errors, max_diags, line, col, "unexpected character in tag <" + el.name + ">");
        tag_ok = false;
        break;
      }
      size_t ab = i;
      while (i < xml.size() && is_name_char(static_cast<unsigned char>(xml[i]))) advance();
      std::string aname(xml.substr(ab, i - ab));
      while (i < xml.size() && std::isspace(static_cast<unsigned char>(xml[i]))) advance();
      if (i >= xml.size() || xml[i] != '=') {
        add_diag(rep.errors, max_diags, line, col, "expected '=' after attribute '" + aname + "'");
        tag_ok = false;
        break;
      }
      advance(); // '='
      while (i < xml.size() && std::isspace(static_cast<unsigned char>(xml[i]))) advance();
      if (i >= xml.size() || (xml[i] != '"' && xml[i] != '\'')) {
        add_diag(rep.errors, max_diags, line, col, "expected quoted value for attribute '" + aname + "'");
        tag_ok = false;
        break;
      }
      const char q = xml[i];
      advance();
      size_t vb = i;
      while (i < xml.size() && xml[i] != q) advance();
      if (i >= xml.size()) {
        add_diag(rep.errors, max_diags, line, col, "unterminated attribute value for '" + aname + "'");
        tag_ok = false;
        break;
      }
      std::string aval(xml.substr(vb, i - vb));
      advance(); // closing quote
      if (el.attrs.size() < 32) {
        el.attrs[std::move(aname)] = std::move(aval);
      }
    }
    if (!tag_ok) break;
    on_open_elem(el, self_closing);
  }

  for (auto it = stack.rbegin(); it != stack.rend(); ++it) {
    add_diag(rep.errors, max_diags, it->line, it->col, "unclosed tag <" + it->name + ">");
  }
  if (elem_count == 0 && rep.errors.empty()) {
    add_diag(rep.errors, max_diags, 1, 1, "no XML elements found");
  }
  if (is_mxml && rep.errors.empty() && root_tag == "score-partwise") {
    if (!seen_part_list) {
      add_diag(rep.errors, max_diags, 1, 1, "MusicXML <score-partwise> missing required <part-list>");
    }
    if (!seen_part) {
      add_diag(rep.errors, max_diags, 1, 1, "MusicXML <score-partwise> missing required <part>");
    }
  }

  rep.summary = "elems=" + std::to_string(elem_count) +
                (is_mxml ? (", measures=" + std::to_string(measure_count) + ", spec=MusicXML-4.0") : "");
  return rep;
}

} // namespace coproc::verify_detail
