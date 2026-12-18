// OMNI-ONLY — DO NOT UPSTREAM
// coproc_proto — Co-Processor #8: <music> deterministic symbolic music engine.
// Supports: chord, analyze, scale, key, interval, transpose, satb,
//           verify_mxml, mxml_summary, verify_abc, abc2mxml.
// SPDX-License-Identifier: Apache-2.0
#include <coproc/music_coproc.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <map>
#include <numeric>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace coproc {
namespace {

constexpr int kLetterPc[7] = {0, 2, 4, 5, 7, 9, 11}; // C D E F G A B
constexpr char kLetterChar[7] = {'C', 'D', 'E', 'F', 'G', 'A', 'B'};

static std::string trim(std::string_view s) {
  size_t a = 0, b = s.size();
  while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
  while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
  return std::string(s.substr(a, b - a));
}

static std::string to_lower(std::string_view s) {
  std::string out(s);
  for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return out;
}

static std::vector<std::string> split_ws(std::string_view s) {
  std::vector<std::string> out;
  size_t i = 0;
  while (i < s.size()) {
    while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
    size_t j = i;
    while (j < s.size() && !std::isspace(static_cast<unsigned char>(s[j]))) ++j;
    if (j > i) out.emplace_back(s.substr(i, j - i));
    i = j;
  }
  return out;
}

static int mod12(int x) {
  int r = x % 12;
  return r < 0 ? r + 12 : r;
}

static int mod7(int x) {
  int r = x % 7;
  return r < 0 ? r + 7 : r;
}

static int letter_index(char c) {
  switch (std::toupper(static_cast<unsigned char>(c))) {
    case 'C': return 0;
    case 'D': return 1;
    case 'E': return 2;
    case 'F': return 3;
    case 'G': return 4;
    case 'A': return 5;
    case 'B': return 6;
    default: return -1;
  }
}

struct Pitch {
  int letter = 0;   // 0=C..6=B
  int alter = 0;    // -2..+2
  int octave = 4;   // MIDI C4 = 60
  bool has_octave = false;

  int pc() const { return mod12(kLetterPc[letter] + alter); }
  int midi() const { return (octave + 1) * 12 + kLetterPc[letter] + alter; }

  std::string name(bool with_octave = false) const {
    std::string s(1, kLetterChar[letter]);
    if (alter == 1) s += '#';
    else if (alter == 2) s += "##";
    else if (alter == -1) s += 'b';
    else if (alter == -2) s += "bb";
    if (with_octave) s += std::to_string(octave);
    return s;
  }
};

static bool parse_pitch_prefix(std::string_view s, Pitch* out, size_t* consumed,
                               bool allow_octave = true) {
  if (s.empty()) return false;
  int li = letter_index(s[0]);
  if (li < 0) return false;
  size_t pos = 1;
  int alt = 0;
  // Handle ASCII #, b, x and UTF-8 ♯ (E2 99 AF) / ♭ (E2 99 AD) / ♮ (E2 99 AE)
  while (pos < s.size()) {
    if (s[pos] == '#') {
      ++alt;
      ++pos;
    } else if (s[pos] == 'b') {
      --alt;
      ++pos;
    } else if (s[pos] == 'x' && alt == 0) {
      alt += 2;
      ++pos;
    } else if (pos + 2 < s.size() && static_cast<unsigned char>(s[pos]) == 0xE2 &&
               static_cast<unsigned char>(s[pos + 1]) == 0x99) {
      unsigned char b2 = static_cast<unsigned char>(s[pos + 2]);
      if (b2 == 0xAF) { ++alt; pos += 3; }
      else if (b2 == 0xAD) { --alt; pos += 3; }
      else if (b2 == 0xAE) { pos += 3; }
      else break;
    } else {
      break;
    }
    if (alt > 2 || alt < -2) return false;
  }
  int oct = 4;
  bool has_oct = false;
  if (allow_octave && pos < s.size()) {
    size_t op = pos;
    bool neg = false;
    if (s[op] == '-' && op + 1 < s.size() && std::isdigit(static_cast<unsigned char>(s[op + 1]))) {
      neg = true;
      ++op;
    }
    if (op < s.size() && std::isdigit(static_cast<unsigned char>(s[op]))) {
      int v = s[op] - '0';
      ++op;
      if (op < s.size() && std::isdigit(static_cast<unsigned char>(s[op]))) {
        v = v * 10 + (s[op] - '0');
        ++op;
      }
      oct = neg ? -v : v;
      if (oct < -1 || oct > 9) return false;
      has_oct = true;
      pos = op;
    }
  }
  out->letter = li;
  out->alter = alt;
  out->octave = oct;
  out->has_octave = has_oct;
  if (consumed) *consumed = pos;
  return true;
}

static bool parse_pitch_exact(std::string_view s, Pitch* out, bool allow_octave = true) {
  size_t used = 0;
  if (!parse_pitch_prefix(s, out, &used, allow_octave)) return false;
  return used == s.size();
}

// Compute exact diatonically-spelled pitch at (d_steps diatonic steps, semitones) above root.
static Pitch spell_interval(const Pitch& root, int d_steps, int semitones) {
  int total_steps = root.letter + d_steps;
  int oct_delta = 0;
  while (total_steps >= 7) { total_steps -= 7; ++oct_delta; }
  while (total_steps < 0) { total_steps += 7; --oct_delta; }
  int target_midi = root.midi() + semitones;
  int natural_midi = (root.octave + oct_delta + 1) * 12 + kLetterPc[total_steps];
  int alt = target_midi - natural_midi;
  // Clamp pathological triple accidentals by enharmonic respelling if ever encountered.
  if (alt > 2 || alt < -2) {
    int pc = mod12(target_midi);
    static constexpr int kSharpL[12] = {0,0,1,1,2,3,3,4,4,5,5,6};
    static constexpr int kSharpA[12] = {0,1,0,1,0,0,1,0,1,0,1,0};
    Pitch p;
    p.letter = kSharpL[pc];
    p.alter = kSharpA[pc];
    p.octave = (target_midi / 12) - 1;
    p.has_octave = root.has_octave;
    return p;
  }
  Pitch p;
  p.letter = total_steps;
  p.alter = alt;
  p.octave = root.octave + oct_delta;
  p.has_octave = root.has_octave;
  return p;
}

static Pitch pc_to_pitch(int pc, bool prefer_flats, int octave = 4) {
  pc = mod12(pc);
  static constexpr int kSL[12] = {0,0,1,1,2,3,3,4,4,5,5,6};
  static constexpr int kSA[12] = {0,1,0,1,0,0,1,0,1,0,1,0};
  static constexpr int kFL[12] = {0,1,1,2,2,3,4,4,5,5,6,6};
  static constexpr int kFA[12] = {0,-1,0,-1,0,0,-1,0,-1,0,-1,0};
  Pitch p;
  p.letter = prefer_flats ? kFL[pc] : kSL[pc];
  p.alter = prefer_flats ? kFA[pc] : kSA[pc];
  p.octave = octave;
  p.has_octave = true;
  return p;
}

// ============================================================================
// 1. CHORD PARSER & SPELLER
// ============================================================================
struct ChordSpec {
  Pitch root;
  std::optional<Pitch> bass;
  std::string quality_str;
  std::vector<std::pair<int, int>> intervals; // (diatonic_step, semitones)
  std::vector<Pitch> notes;
};

static bool parse_chord_symbol(std::string_view raw, ChordSpec* out, std::string* err) {
  std::string s = trim(raw);
  if (s.empty()) {
    if (err) *err = "empty chord symbol";
    return false;
  }
  // Optional slash bass
  std::optional<Pitch> bass;
  size_t slash = s.find('/');
  if (slash != std::string::npos) {
    Pitch b;
    if (!parse_pitch_exact(s.substr(slash + 1), &b, false)) {
      if (err) *err = "invalid slash bass in '" + s + "'";
      return false;
    }
    bass = b;
    s = s.substr(0, slash);
  }
  Pitch root;
  size_t pos = 0;
  if (!parse_pitch_prefix(s, &root, &pos, false)) {
    if (err) *err = "invalid chord root in '" + s + "'";
    return false;
  }
  root.octave = 4;
  root.has_octave = true;
  std::string qual = s.substr(pos);

  // Normalize unicode symbols
  std::string q;
  for (size_t i = 0; i < qual.size();) {
    if (i + 1 < qual.size() && static_cast<unsigned char>(qual[i]) == 0xC2 &&
        static_cast<unsigned char>(qual[i + 1]) == 0xB0) {
      q += "dim";
      i += 2;
    } else if (i + 1 < qual.size() && static_cast<unsigned char>(qual[i]) == 0xC3 &&
               static_cast<unsigned char>(qual[i + 1]) == 0xB8) {
      q += "m7b5";
      i += 2;
    } else if (i + 2 < qual.size() && static_cast<unsigned char>(qual[i]) == 0xE2 &&
               static_cast<unsigned char>(qual[i + 1]) == 0x96 &&
               static_cast<unsigned char>(qual[i + 2]) == 0xB3) {
      q += "maj";
      i += 3;
    } else if (i + 2 < qual.size() && static_cast<unsigned char>(qual[i]) == 0xE2 &&
               static_cast<unsigned char>(qual[i + 1]) == 0x99 &&
               static_cast<unsigned char>(qual[i + 2]) == 0xAF) {
      q += '#';
      i += 3;
    } else if (i + 2 < qual.size() && static_cast<unsigned char>(qual[i]) == 0xE2 &&
               static_cast<unsigned char>(qual[i + 1]) == 0x99 &&
               static_cast<unsigned char>(qual[i + 2]) == 0xAD) {
      q += 'b';
      i += 3;
    } else {
      q.push_back(qual[i++]);
    }
  }

  // Intervals map: degree (1..13) -> semitones
  std::map<int, int> deg;
  deg[1] = 0;
  deg[3] = 4;
  deg[5] = 7;

  std::string ql = to_lower(q);
  // Strip parentheses for easier alteration parsing
  std::string clean;
  for (char c : ql) {
    if (c != '(' && c != ')' && c != ' ') clean.push_back(c);
  }
  size_t p = 0;
  auto starts = [&](std::string_view pfx) -> bool {
    if (clean.compare(p, pfx.size(), pfx) == 0) {
      p += pfx.size();
      return true;
    }
    return false;
  };

  // Base triad quality
  bool is_maj_prefix = false;
  bool is_dim = false;
  bool is_power = false;
  if (starts("maj") || starts("ma") ||
      (!q.empty() && q[0] == 'M' && (q.size() == 1 || q[1] == '7' || q[1] == '9' || q[1] == '1'))) {
    if (p == 0 && !q.empty() && q[0] == 'M') p = 1;
    is_maj_prefix = true;
  } else if (starts("min") || starts("mi") || starts("m") || starts("-")) {
    deg[3] = 3;
  } else if (starts("dim") || starts("o")) {
    deg[3] = 3;
    deg[5] = 6;
    is_dim = true;
  } else if (starts("aug") || starts("+")) {
    deg[5] = 8;
  } else if (starts("sus2")) {
    deg.erase(3);
    deg[2] = 2;
  } else if (starts("sus4") || starts("sus")) {
    deg.erase(3);
    deg[4] = 5;
  } else if (clean == "5") {
    deg.erase(3);
    p = 1;
    is_power = true;
  }

  // Extension number
  if (!is_power && p < clean.size()) {
    if (starts("maj13") || starts("ma13")) {
      deg[7] = 11; deg[9] = 14; deg[11] = 17; deg[13] = 21;
    } else if (starts("maj11") || starts("ma11")) {
      deg[7] = 11; deg[9] = 14; deg[11] = 17;
    } else if (starts("maj9") || starts("ma9")) {
      deg[7] = 11; deg[9] = 14;
    } else if (starts("maj7") || starts("ma7")) {
      deg[7] = 11;
    } else if (starts("6/9") || starts("69")) {
      deg[6] = 9; deg[9] = 14;
    } else if (starts("13")) {
      deg[7] = is_maj_prefix ? 11 : 10;
      deg[9] = 14;
      deg[13] = 21;
    } else if (starts("11")) {
      deg[7] = is_maj_prefix ? 11 : 10;
      deg[9] = 14;
      deg[11] = 17;
    } else if (starts("9")) {
      deg[7] = is_maj_prefix ? 11 : (is_dim ? 9 : 10);
      deg[9] = 14;
    } else if (starts("7")) {
      deg[7] = is_maj_prefix ? 11 : (is_dim ? 9 : 10);
    } else if (starts("6")) {
      deg[6] = 9;
    }
  }

  // Remaining modifiers & alterations (sus, add, alt, b5, #5, b9, #9, #11, b13, no3, no5)
  int guard = 0;
  while (p < clean.size() && ++guard < 16) {
    if (starts("sus4") || starts("sus")) {
      deg.erase(3); deg[4] = 5;
    } else if (starts("sus2")) {
      deg.erase(3); deg[2] = 2;
    } else if (starts("add9")) {
      deg[9] = 14;
    } else if (starts("add11")) {
      deg[11] = 17;
    } else if (starts("add13")) {
      deg[13] = 21;
    } else if (starts("add2")) {
      deg[2] = 2;
    } else if (starts("add4")) {
      deg[4] = 5;
    } else if (starts("alt")) {
      deg[5] = 6;
      deg[7] = 10;
      deg[9] = 13;
      deg[13] = 20;
    } else if (starts("b5") || starts("-5")) {
      deg[5] = 6;
    } else if (starts("#5") || starts("+5") || starts("aug")) {
      deg[5] = 8;
    } else if (starts("b9") || starts("-9")) {
      deg[9] = 13;
    } else if (starts("#9") || starts("+9")) {
      deg[9] = 15;
    } else if (starts("#11") || starts("+11")) {
      deg[11] = 18;
    } else if (starts("b13") || starts("-13")) {
      deg[13] = 20;
    } else if (starts("no3") || starts("omit3")) {
      deg.erase(3);
    } else if (starts("no5") || starts("omit5")) {
      deg.erase(5);
    } else if (starts("maj7") || starts("ma7")) {
      deg[7] = 11;
    } else if (starts("6")) {
      deg[6] = 9;
    } else {
      if (err) *err = "unrecognized chord modifier '" + clean.substr(p) + "' in '" + std::string(raw) + "'";
      return false;
    }
  }

  out->root = root;
  out->bass = bass;
  out->quality_str = qual;
  out->intervals.clear();
  out->notes.clear();
  for (const auto& [d, st] : deg) {
    out->intervals.emplace_back(d - 1, st);
    out->notes.push_back(spell_interval(root, d - 1, st));
  }
  return true;
}

static std::string interval_name(int d_steps, int semitones) {
  bool neg = (d_steps < 0 || (d_steps == 0 && semitones < 0));
  int ds = std::abs(d_steps);
  int st = std::abs(semitones);
  int octs = ds / 7;
  int rem_d = ds % 7;
  int rem_st = st - octs * 12;
  static constexpr int kMajorOrPerf[7] = {0, 2, 4, 5, 7, 9, 11};
  static constexpr bool kIsPerf[7] = {true, false, false, true, true, false, false};
  int diff = rem_st - kMajorOrPerf[rem_d];
  std::string q;
  if (kIsPerf[rem_d]) {
    if (diff == 0) q = "P";
    else if (diff == 1) q = "A";
    else if (diff == 2) q = "AA";
    else if (diff == -1) q = "d";
    else if (diff == -2) q = "dd";
    else q = "?";
  } else {
    if (diff == 0) q = "M";
    else if (diff == -1) q = "m";
    else if (diff == -2) q = "d";
    else if (diff == 1) q = "A";
    else if (diff == 2) q = "AA";
    else q = "?";
  }
  return (neg ? "-" : "") + q + std::to_string(ds + 1);
}

static std::string handle_chord(std::string_view arg) {
  ChordSpec cs;
  std::string err;
  if (!parse_chord_symbol(arg, &cs, &err)) return "ERROR: " + err;
  std::ostringstream os;
  os << cs.root.name(false) << cs.quality_str;
  if (cs.bass) os << "/" << cs.bass->name(false);
  os << " | Notes:";
  for (const auto& n : cs.notes) os << ' ' << n.name(false);
  os << " | Intervals:";
  for (const auto& [ds, st] : cs.intervals) os << ' ' << interval_name(ds, st);
  os << " | MIDI(oct4):";
  for (const auto& n : cs.notes) os << ' ' << n.midi();
  if (cs.bass) {
    Pitch b = *cs.bass;
    b.octave = 3;
    os << " | Bass: " << b.name(false) << " (MIDI " << b.midi() << ")";
  }
  return os.str();
}

// ============================================================================
// 2. SCALE & KEY ENGINE
// ============================================================================
struct ScaleDef {
  const char* name;
  std::vector<std::pair<int, int>> steps; // (diatonic_step, semitones)
};

static const std::vector<ScaleDef>& all_scales() {
  static const std::vector<ScaleDef> kScales = {
      {"major", {{0,0},{1,2},{2,4},{3,5},{4,7},{5,9},{6,11}}},
      {"ionian", {{0,0},{1,2},{2,4},{3,5},{4,7},{5,9},{6,11}}},
      {"minor", {{0,0},{1,2},{2,3},{3,5},{4,7},{5,8},{6,10}}},
      {"natural_minor", {{0,0},{1,2},{2,3},{3,5},{4,7},{5,8},{6,10}}},
      {"aeolian", {{0,0},{1,2},{2,3},{3,5},{4,7},{5,8},{6,10}}},
      {"harmonic_minor", {{0,0},{1,2},{2,3},{3,5},{4,7},{5,8},{6,11}}},
      {"melodic_minor", {{0,0},{1,2},{2,3},{3,5},{4,7},{5,9},{6,11}}},
      {"dorian", {{0,0},{1,2},{2,3},{3,5},{4,7},{5,9},{6,10}}},
      {"phrygian", {{0,0},{1,1},{2,3},{3,5},{4,7},{5,8},{6,10}}},
      {"lydian", {{0,0},{1,2},{2,4},{3,6},{4,7},{5,9},{6,11}}},
      {"mixolydian", {{0,0},{1,2},{2,4},{3,5},{4,7},{5,9},{6,10}}},
      {"locrian", {{0,0},{1,1},{2,3},{3,5},{4,6},{5,8},{6,10}}},
      {"major_pentatonic", {{0,0},{1,2},{2,4},{4,7},{5,9}}},
      {"minor_pentatonic", {{0,0},{2,3},{3,5},{4,7},{6,10}}},
      {"blues", {{0,0},{2,3},{3,5},{3,6},{4,7},{6,10}}},
      {"whole_tone", {{0,0},{1,2},{2,4},{3,6},{4,8},{5,10}}},
      {"lydian_dominant", {{0,0},{1,2},{2,4},{3,6},{4,7},{5,9},{6,10}}},
      {"phrygian_dominant", {{0,0},{1,1},{2,4},{3,5},{4,7},{5,8},{6,10}}},
      {"altered", {{0,0},{1,1},{2,3},{2,4},{4,6},{5,8},{6,10}}},
      {"diminished_hw", {{0,0},{1,1},{2,3},{2,4},{3,6},{4,7},{5,9},{6,10}}},
      {"diminished_wh", {{0,0},{1,2},{2,3},{3,5},{3,6},{4,8},{5,9},{6,11}}},
      {"bebop_dominant", {{0,0},{1,2},{2,4},{3,5},{4,7},{5,9},{6,10},{6,11}}},
  };
  return kScales;
}

static std::string handle_scale(std::string_view arg) {
  auto toks = split_ws(arg);
  if (toks.empty()) return "ERROR: usage: scale <root> [mode]";
  Pitch root;
  if (!parse_pitch_exact(toks[0], &root, false)) return "ERROR: invalid root '" + toks[0] + "'";
  root.octave = 4;
  root.has_octave = true;
  std::string mode = "major";
  if (toks.size() >= 2) {
    mode = to_lower(toks[1]);
    for (size_t i = 2; i < toks.size(); ++i) mode += "_" + to_lower(toks[i]);
  }
  const ScaleDef* found = nullptr;
  for (const auto& sc : all_scales()) {
    if (mode == sc.name) { found = &sc; break; }
  }
  if (!found) return "ERROR: unknown scale mode '" + mode + "'";
  std::ostringstream os;
  os << root.name(false) << " " << found->name << ":";
  for (const auto& [ds, st] : found->steps) {
    os << ' ' << spell_interval(root, ds, st).name(false);
  }
  return os.str();
}

static std::string handle_key(std::string_view arg) {
  auto toks = split_ws(arg);
  if (toks.empty()) return "ERROR: usage: key <root> [major|minor]";
  Pitch root;
  std::string raw_root = toks[0];
  bool is_minor = false;
  if (raw_root.size() >= 2 && raw_root.back() == 'm' &&
      (toks.size() == 1 || to_lower(toks[1]) != "major")) {
    is_minor = true;
    raw_root.pop_back();
  }
  if (toks.size() >= 2) {
    std::string m = to_lower(toks[1]);
    if (m == "minor" || m == "min" || m == "m") is_minor = true;
    else if (m == "major" || m == "maj") is_minor = false;
    else return "ERROR: key mode must be major or minor";
  }
  if (!parse_pitch_exact(raw_root, &root, false)) return "ERROR: invalid key root '" + toks[0] + "'";
  root.octave = 4;
  root.has_octave = true;

  static constexpr int kMajSteps[7] = {0,2,4,5,7,9,11};
  static constexpr int kMinSteps[7] = {0,2,3,5,7,8,10};
  const int* st = is_minor ? kMinSteps : kMajSteps;
  std::vector<Pitch> deg(7);
  int sharps = 0, flats = 0;
  for (int i = 0; i < 7; ++i) {
    deg[i] = spell_interval(root, i, st[i]);
    if (deg[i].alter > 0) sharps += deg[i].alter;
    if (deg[i].alter < 0) flats += -deg[i].alter;
  }
  static constexpr const char* kSharpOrder[7] = {"F#","C#","G#","D#","A#","E#","B#"};
  static constexpr const char* kFlatOrder[7]  = {"Bb","Eb","Ab","Db","Gb","Cb","Fb"};

  std::ostringstream os;
  os << "Key: " << root.name(false) << (is_minor ? " minor" : " major") << " | Sig: ";
  if (sharps == 0 && flats == 0) {
    os << "0 accidentals";
  } else if (sharps > 0 && flats == 0 && sharps <= 7) {
    os << sharps << "# (";
    for (int i = 0; i < sharps; ++i) os << (i ? " " : "") << kSharpOrder[i];
    os << ")";
  } else if (flats > 0 && sharps == 0 && flats <= 7) {
    os << flats << "b (";
    for (int i = 0; i < flats; ++i) os << (i ? " " : "") << kFlatOrder[i];
    os << ")";
  } else {
    os << "theoretical (" << sharps << "#, " << flats << "b)";
  }
  Pitch rel = is_minor ? deg[2] : deg[5];
  os << " | Relative: " << rel.name(false) << (is_minor ? " major" : " minor");
  os << " | Scale:";
  for (const auto& p : deg) os << ' ' << p.name(false);

  static constexpr const char* kMajRom[7] = {"I","ii","iii","IV","V","vi","vii°"};
  static constexpr const char* kMajQ[7]   = {"","m","m","","","m","dim"};
  static constexpr const char* kMaj7Q[7]  = {"maj7","m7","m7","maj7","7","m7","m7b5"};
  static constexpr const char* kMinRom[7] = {"i","ii°","III","iv","v","VI","VII"};
  static constexpr const char* kMinQ[7]   = {"m","dim","","m","m","",""};
  static constexpr const char* kMin7Q[7]  = {"m7","m7b5","maj7","m7","m7","maj7","7"};

  os << "\nDiatonic triads:";
  for (int i = 0; i < 7; ++i) {
    os << ' ' << (is_minor ? kMinRom[i] : kMajRom[i]) << '=' << deg[i].name(false)
       << (is_minor ? kMinQ[i] : kMajQ[i]);
  }
  os << "\nDiatonic 7ths:";
  for (int i = 0; i < 7; ++i) {
    os << ' ' << deg[i].name(false) << (is_minor ? kMin7Q[i] : kMaj7Q[i]);
  }
  return os.str();
}

// ============================================================================
// 3. INTERVAL & CHORD ANALYZER
// ============================================================================
static std::string handle_interval(std::string_view arg) {
  auto toks = split_ws(arg);
  if (toks.size() < 2) return "ERROR: usage: interval <note1> <note2>";
  Pitch p1, p2;
  if (!parse_pitch_exact(toks[0], &p1, true)) return "ERROR: invalid note '" + toks[0] + "'";
  if (!parse_pitch_exact(toks[1], &p2, true)) return "ERROR: invalid note '" + toks[1] + "'";
  int d_steps = 0;
  int st = 0;
  if (p1.has_octave && p2.has_octave) {
    d_steps = (p2.octave - p1.octave) * 7 + (p2.letter - p1.letter);
    st = p2.midi() - p1.midi();
  } else {
    d_steps = mod7(p2.letter - p1.letter);
    st = mod12(p2.pc() - p1.pc());
    if (d_steps == 0 && st == 1) { /* A1 */ }
    else if (d_steps == 0 && st == 11) { st = -1; }
  }
  int inv_d = (d_steps == 0) ? 0 : (7 - (std::abs(d_steps) % 7)) % 7;
  int inv_st = (st == 0) ? 0 : (12 - (std::abs(st) % 12)) % 12;
  std::ostringstream os;
  os << p1.name(p1.has_octave) << " -> " << p2.name(p2.has_octave)
     << " = " << interval_name(d_steps, st)
     << " (" << st << " semitones, inversion " << interval_name(inv_d, inv_st) << ")";
  return os.str();
}

struct ChordTemplate {
  const char* suffix;
  std::vector<int> pcs; // relative to root
};

static const std::vector<ChordTemplate>& chord_templates() {
  static const std::vector<ChordTemplate> kT = {
      {"", {0,4,7}},
      {"m", {0,3,7}},
      {"dim", {0,3,6}},
      {"aug", {0,4,8}},
      {"sus2", {0,2,7}},
      {"sus4", {0,5,7}},
      {"5", {0,7}},
      {"maj7", {0,4,7,11}},
      {"7", {0,4,7,10}},
      {"m7", {0,3,7,10}},
      {"m7b5", {0,3,6,10}},
      {"dim7", {0,3,6,9}},
      {"mMaj7", {0,3,7,11}},
      {"6", {0,4,7,9}},
      {"m6", {0,3,7,9}},
      {"add9", {0,2,4,7}},
      {"madd9", {0,2,3,7}},
      {"7sus4", {0,5,7,10}},
      {"aug7", {0,4,8,10}},
      {"maj9", {0,2,4,7,11}},
      {"9", {0,2,4,7,10}},
      {"m9", {0,2,3,7,10}},
      {"7b9", {0,1,4,7,10}},
      {"7#9", {0,3,4,7,10}},
  };
  return kT;
}

static std::string identify_chord_short(const std::vector<Pitch>& pitches,
                                        std::optional<std::pair<Pitch, bool>> key_ctx = std::nullopt) {
  if (pitches.empty()) return "?";
  std::set<int> pcset;
  for (const auto& p : pitches) pcset.insert(p.pc());
  int bass_pc = pitches.front().pc();
  const Pitch* bass_p = &pitches.front();
  if (std::all_of(pitches.begin(), pitches.end(), [](const Pitch& p) { return p.has_octave; })) {
    auto it = std::min_element(pitches.begin(), pitches.end(),
                               [](const Pitch& a, const Pitch& b) { return a.midi() < b.midi(); });
    bass_pc = it->pc();
    bass_p = &(*it);
  }

  struct Match {
    Pitch root;
    std::string suffix;
    int inv = 0; // 0=root, 1=1st, 2=2nd, 3=3rd
    int score = 0;
  };
  std::vector<Match> matches;

  for (const auto& cand : pitches) {
    int r = cand.pc();
    std::set<int> rel;
    for (int pc : pcset) rel.insert(mod12(pc - r));
    for (const auto& tmpl : chord_templates()) {
      std::set<int> tset(tmpl.pcs.begin(), tmpl.pcs.end());
      if (rel == tset) {
        int inv = 0;
        int b_rel = mod12(bass_pc - r);
        for (size_t i = 0; i < tmpl.pcs.size(); ++i) {
          if (tmpl.pcs[i] == b_rel) { inv = static_cast<int>(i); break; }
        }
        // Prefer root position and simpler triads/7ths
        int sc = (inv == 0 ? 100 : 50 - inv * 5) - static_cast<int>(tmpl.pcs.size());
        matches.push_back({cand, tmpl.suffix, inv, sc});
      }
    }
  }
  if (matches.empty()) return "unrecognized";
  std::sort(matches.begin(), matches.end(),
            [](const Match& a, const Match& b) { return a.score > b.score; });
  // Deduplicate by (root.pc, suffix)
  const auto& best = matches.front();
  std::ostringstream os;
  os << best.root.name(false) << best.suffix;
  if (best.inv > 0) os << "/" << bass_p->name(false);
  static constexpr const char* kInvName[4] = {"root pos", "1st inv", "2nd inv", "3rd inv"};
  os << " (" << kInvName[std::min(best.inv, 3)];
  if (key_ctx) {
    int diff = mod12(best.root.pc() - key_ctx->first.pc());
    bool minor_key = key_ctx->second;
    static const std::map<int, const char*> kMajDeg = {
        {0,"I"},{1,"bII"},{2,"II"},{3,"bIII"},{4,"III"},{5,"IV"},
        {6,"#IV"},{7,"V"},{8,"bVI"},{9,"VI"},{10,"bVII"},{11,"VII"}};
    static const std::map<int, const char*> kMinDeg = {
        {0,"I"},{1,"bII"},{2,"II"},{3,"III"},{4,"#III"},{5,"IV"},
        {6,"#IV"},{7,"V"},{8,"VI"},{9,"#VI"},{10,"VII"},{11,"#VII"}};
    std::string rn = (minor_key ? kMinDeg.at(diff) : kMajDeg.at(diff));
    bool lower = (best.suffix == "m" || best.suffix == "m7" || best.suffix == "dim" ||
                  best.suffix == "m7b5" || best.suffix == "dim7" || best.suffix == "m6" ||
                  best.suffix == "m9");
    if (lower) {
      for (char& c : rn) {
        if (c == 'I' || c == 'V') c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
      }
    }
    if (best.suffix == "dim" || best.suffix == "dim7") rn += "°";
    else if (best.suffix == "m7b5") rn += "ø";
    else if (best.suffix == "aug" || best.suffix == "aug7") rn += "+";

    bool is7 = (best.suffix.find('7') != std::string::npos);
    if (is7) {
      static constexpr const char* kFig7[4] = {"7", "65", "43", "42"};
      rn += kFig7[std::min(best.inv, 3)];
    } else if (best.inv == 1) {
      rn += "6";
    } else if (best.inv == 2) {
      rn += "64";
    }
    os << ", " << rn << " in " << key_ctx->first.name(false)
       << (minor_key ? " minor" : " major");
  }
  os << ")";
  return os.str();
}

static std::string handle_analyze(std::string_view arg) {
  auto toks = split_ws(arg);
  if (toks.empty()) return "ERROR: usage: analyze <note1> <note2> ... [in <key> [major|minor]]";
  std::vector<Pitch> pitches;
  std::optional<std::pair<Pitch, bool>> key_ctx;
  for (size_t i = 0; i < toks.size(); ++i) {
    if (to_lower(toks[i]) == "in" && i + 1 < toks.size()) {
      std::string kr = toks[i + 1];
      bool minor = false;
      if (kr.size() >= 2 && kr.back() == 'm' && (i + 2 >= toks.size() || to_lower(toks[i + 2]) != "major")) {
        minor = true;
        kr.pop_back();
      }
      if (i + 2 < toks.size()) {
        std::string km = to_lower(toks[i + 2]);
        if (km == "minor" || km == "min" || km == "m") minor = true;
      }
      Pitch kp;
      if (!parse_pitch_exact(kr, &kp, false)) return "ERROR: invalid key '" + toks[i + 1] + "'";
      key_ctx = std::make_pair(kp, minor);
      break;
    }
    Pitch p;
    if (!parse_pitch_exact(toks[i], &p, true)) return "ERROR: invalid note '" + toks[i] + "'";
    pitches.push_back(p);
  }
  if (pitches.size() < 2) return "ERROR: analyze requires at least 2 notes";
  return identify_chord_short(pitches, key_ctx);
}

// ============================================================================
// 4. ENHARMONIC-PRESERVING TRANSPOSER
// ============================================================================
static std::string handle_transpose(std::string_view arg) {
  size_t bar = arg.find('|');
  if (bar == std::string_view::npos) {
    return "ERROR: usage: transpose <from_key> <to_key> | <notes_or_chords>  OR  transpose <semitones> | <notes>";
  }
  auto spec = split_ws(arg.substr(0, bar));
  auto items = split_ws(arg.substr(bar + 1));
  if (spec.empty() || items.empty()) return "ERROR: missing transposition interval or notes";

  int d_steps = 0;
  int semitones = 0;
  bool use_diatonic = false;
  bool prefer_flats = false;

  if (spec.size() == 1) {
    char* endp = nullptr;
    long v = std::strtol(spec[0].c_str(), &endp, 10);
    if (!endp || *endp != '\0' || v < -48 || v > 48) {
      return "ERROR: invalid semitone offset '" + spec[0] + "'";
    }
    semitones = static_cast<int>(v);
    prefer_flats = (semitones < 0);
  } else {
    Pitch k1, k2;
    std::string s1 = spec[0], s2 = spec[1];
    if (s1.size() >= 2 && s1.back() == 'm') s1.pop_back();
    if (s2.size() >= 2 && s2.back() == 'm') s2.pop_back();
    if (!parse_pitch_exact(s1, &k1, false) || !parse_pitch_exact(s2, &k2, false)) {
      return "ERROR: invalid keys '" + spec[0] + "' -> '" + spec[1] + "'";
    }
    d_steps = mod7(k2.letter - k1.letter);
    semitones = mod12(k2.pc() - k1.pc());
    if (semitones > 6) {
      semitones -= 12;
      d_steps -= 7;
    }
    use_diatonic = true;
    prefer_flats = (k2.alter < 0 || k2.letter == 3);
  }

  std::ostringstream os;
  for (size_t i = 0; i < items.size(); ++i) {
    if (i) os << ' ';
    const std::string& tok = items[i];
    if (tok == "|" || tok == "||" || tok == "-" || tok == ";") {
      os << tok;
      continue;
    }
    Pitch p;
    size_t used = 0;
    if (!parse_pitch_prefix(tok, &p, &used, true)) {
      os << tok;
      continue;
    }
    auto xpose = [&](Pitch in) -> Pitch {
      if (use_diatonic) return spell_interval(in, d_steps, semitones);
      int m = in.midi() + semitones;
      Pitch r = pc_to_pitch(m, prefer_flats, (m / 12) - 1);
      r.has_octave = in.has_octave;
      return r;
    };
    if (used == tok.size()) {
      os << xpose(p).name(p.has_octave);
    } else {
      // Chord symbol (possibly with slash bass)
      Pitch root;
      size_t rused = 0;
      parse_pitch_prefix(tok, &root, &rused, false);
      std::string rest = tok.substr(rused);
      size_t sl = rest.find('/');
      if (sl != std::string::npos) {
        Pitch bass;
        if (parse_pitch_exact(rest.substr(sl + 1), &bass, false)) {
          os << xpose(root).name(false) << rest.substr(0, sl) << '/' << xpose(bass).name(false);
          continue;
        }
      }
      os << xpose(root).name(false) << rest;
    }
  }
  return os.str();
}

// ============================================================================
// 5. SATB 4-PART VOICE-LEADING CHECKER
// ============================================================================
static std::string handle_satb(std::string_view arg) {
  // Split chords by ';' or newline
  std::vector<std::array<Pitch, 4>> chords;
  size_t pos = 0;
  while (pos < arg.size()) {
    size_t sep = arg.find_first_of(";\n", pos);
    std::string seg = trim(sep == std::string_view::npos ? arg.substr(pos) : arg.substr(pos, sep - pos));
    if (!seg.empty()) {
      auto toks = split_ws(seg);
      if (toks.size() != 4) {
        return "ERROR: each SATB beat needs 4 pitches (S A T B), got " + std::to_string(toks.size()) +
               " in '" + seg + "'";
      }
      std::array<Pitch, 4> c;
      for (int v = 0; v < 4; ++v) {
        if (!parse_pitch_exact(toks[v], &c[v], true) || !c[v].has_octave) {
          return "ERROR: SATB requires pitch+octave (e.g. C4), bad token '" + toks[v] + "'";
        }
      }
      chords.push_back(c);
    }
    if (sep == std::string_view::npos) break;
    pos = sep + 1;
  }
  if (chords.empty()) return "ERROR: usage: satb S4 A4 T3 B2 ; S4 A4 T3 B2 ...";

  // Standard choral ranges (MIDI): S C4(60)-A5(81), A F3(53)-D5(74), T C3(48)-A4(69), B E2(40)-E4(64)
  static constexpr int kMinM[4] = {60, 53, 48, 40};
  static constexpr int kMaxM[4] = {81, 74, 69, 64};
  static constexpr const char* kVName[4] = {"S", "A", "T", "B"};

  std::vector<std::string> issues;
  std::ostringstream summary;
  summary << "Beats: ";
  for (size_t i = 0; i < chords.size(); ++i) {
    const auto& c = chords[i];
    std::vector<Pitch> pv(c.begin(), c.end());
    if (i) summary << " -> ";
    summary << "b" << (i + 1) << ":" << identify_chord_short(pv);

    for (int v = 0; v < 4; ++v) {
      int m = c[v].midi();
      if (m < kMinM[v] || m > kMaxM[v]) {
        issues.push_back("b" + std::to_string(i + 1) + " range: " + kVName[v] + " " + c[v].name(true));
      }
    }
    for (int v = 0; v < 3; ++v) {
      if (c[v].midi() < c[v + 1].midi()) {
        issues.push_back("b" + std::to_string(i + 1) + " voice crossing: " + kVName[v] + "<" + kVName[v + 1]);
      }
    }
    if (c[0].midi() - c[1].midi() > 12) {
      issues.push_back("b" + std::to_string(i + 1) + " spacing: S-A > octave");
    }
    if (c[1].midi() - c[2].midi() > 12) {
      issues.push_back("b" + std::to_string(i + 1) + " spacing: A-T > octave");
    }

    if (i > 0) {
      const auto& prev = chords[i - 1];
      for (int a = 0; a < 4; ++a) {
        for (int b = a + 1; b < 4; ++b) {
          int d1 = prev[a].midi() - prev[b].midi();
          int d2 = c[a].midi() - c[b].midi();
          int ma = c[a].midi() - prev[a].midi();
          int mb = c[b].midi() - prev[b].midi();
          if (ma == 0 && mb == 0) continue; // static
          int r1 = mod12(d1), r2 = mod12(d2);
          bool similar = (ma > 0 && mb > 0) || (ma < 0 && mb < 0);
          if (r1 == 7 && r2 == 7 && (ma != 0 || mb != 0)) {
            if (similar) {
              issues.push_back("b" + std::to_string(i) + "->" + std::to_string(i + 1) +
                               " parallel 5ths (" + kVName[a] + "-" + kVName[b] + ")");
            } else if ((ma > 0 && mb < 0) || (ma < 0 && mb > 0)) {
              issues.push_back("b" + std::to_string(i) + "->" + std::to_string(i + 1) +
                               " contrary 5ths (" + kVName[a] + "-" + kVName[b] + ")");
            }
          }
          if (r1 == 0 && r2 == 0 && (ma != 0 || mb != 0)) {
            if (similar) {
              issues.push_back("b" + std::to_string(i) + "->" + std::to_string(i + 1) +
                               " parallel 8ves/unisons (" + kVName[a] + "-" + kVName[b] + ")");
            } else if ((ma > 0 && mb < 0) || (ma < 0 && mb > 0)) {
              issues.push_back("b" + std::to_string(i) + "->" + std::to_string(i + 1) +
                               " contrary 8ves (" + kVName[a] + "-" + kVName[b] + ")");
            }
          }
          // Direct (hidden) 5th/8ve in outer voices S-B with leap in soprano (>2 semitones)
          if (a == 0 && b == 3 && similar && std::abs(ma) > 2 && (r2 == 0 || r2 == 7) && r1 != r2) {
            issues.push_back("b" + std::to_string(i) + "->" + std::to_string(i + 1) +
                             " direct " + (r2 == 0 ? "8ve" : "5th") + " (S-B, soprano leap)");
          }
        }
      }
    }
  }

  std::ostringstream os;
  os << (issues.empty() ? "OK: clean 4-part voice-leading\n" : "ISSUES (" + std::to_string(issues.size()) + "):\n");
  for (const auto& is : issues) os << "  - " << is << "\n";
  os << summary.str();
  return os.str();
}

// ============================================================================
// 6. MUSICXML 4.0 PARSER, RHYTHM VALIDATOR & SUMMARY
// ============================================================================
struct XmlToken {
  enum Kind { Open, Close, SelfClose, Text } kind = Text;
  std::string name;
  std::map<std::string, std::string> attrs;
  std::string text;
};

static bool tokenize_xml(std::string_view xml, std::vector<XmlToken>* out, std::string* err) {
  size_t i = 0;
  const size_t n = xml.size();
  while (i < n) {
    if (xml[i] == '<') {
      if (i + 4 <= n && xml.substr(i, 4) == "<!--") {
        size_t end = xml.find("-->", i + 4);
        if (end == std::string_view::npos) { if (err) *err = "unclosed XML comment"; return false; }
        i = end + 3;
        continue;
      }
      if (i + 2 <= n && (xml[i + 1] == '?' || xml[i + 1] == '!')) {
        size_t end = xml.find('>', i + 2);
        if (end == std::string_view::npos) { if (err) *err = "unclosed XML declaration"; return false; }
        i = end + 1;
        continue;
      }
      size_t end = xml.find('>', i + 1);
      if (end == std::string_view::npos) { if (err) *err = "unclosed '<' tag"; return false; }
      std::string inner = trim(xml.substr(i + 1, end - i - 1));
      i = end + 1;
      if (inner.empty()) { if (err) *err = "empty XML tag <>"; return false; }
      XmlToken tok;
      if (inner[0] == '/') {
        tok.kind = XmlToken::Close;
        tok.name = trim(inner.substr(1));
      } else {
        if (inner.back() == '/') {
          tok.kind = XmlToken::SelfClose;
          inner.pop_back();
          inner = trim(inner);
        } else {
          tok.kind = XmlToken::Open;
        }
        size_t sp = 0;
        while (sp < inner.size() && !std::isspace(static_cast<unsigned char>(inner[sp]))) ++sp;
        tok.name = inner.substr(0, sp);
        // Parse simple attributes key="val" or key='val'
        size_t ap = sp;
        while (ap < inner.size()) {
          while (ap < inner.size() && std::isspace(static_cast<unsigned char>(inner[ap]))) ++ap;
          size_t eq = inner.find('=', ap);
          if (eq == std::string::npos) break;
          std::string k = trim(inner.substr(ap, eq - ap));
          size_t vp = eq + 1;
          while (vp < inner.size() && std::isspace(static_cast<unsigned char>(inner[vp]))) ++vp;
          if (vp >= inner.size()) break;
          char q = inner[vp];
          if (q == '"' || q == '\'') {
            size_t ve = inner.find(q, vp + 1);
            if (ve == std::string::npos) { if (err) *err = "unclosed attribute quote in <" + tok.name + ">"; return false; }
            tok.attrs[k] = inner.substr(vp + 1, ve - vp - 1);
            ap = ve + 1;
          } else {
            size_t ve = vp;
            while (ve < inner.size() && !std::isspace(static_cast<unsigned char>(inner[ve]))) ++ve;
            tok.attrs[k] = inner.substr(vp, ve - vp);
            ap = ve;
          }
        }
      }
      out->push_back(std::move(tok));
    } else {
      size_t nxt = xml.find('<', i);
      if (nxt == std::string_view::npos) nxt = n;
      std::string t = trim(xml.substr(i, nxt - i));
      if (!t.empty()) {
        XmlToken tok;
        tok.kind = XmlToken::Text;
        tok.text = std::move(t);
        out->push_back(std::move(tok));
      }
      i = nxt;
    }
  }
  return true;
}

static std::string fifths_to_key_name(int fifths, std::string_view mode) {
  static constexpr const char* kMaj[15] = {
      "Cb","Gb","Db","Ab","Eb","Bb","F","C","G","D","A","E","B","F#","C#"};
  static constexpr const char* kMin[15] = {
      "Ab","Eb","Bb","F","C","G","D","A","E","B","F#","C#","G#","D#","A#"};
  int idx = fifths + 7;
  if (idx < 0 || idx > 14) return "fifths=" + std::to_string(fifths);
  bool is_min = (to_lower(mode) == "minor");
  return std::string(is_min ? kMin[idx] : kMaj[idx]) + (is_min ? " min" : " maj");
}

static std::string handle_mxml(std::string_view xml, bool summary_mode) {
  std::vector<XmlToken> toks;
  std::string err;
  if (!tokenize_xml(xml, &toks, &err)) return "ERROR: MusicXML parse error: " + err;

  // Validate XML tag balance and walk parts/measures/notes
  std::vector<std::string> stack;
  std::vector<std::string> errors;
  std::ostringstream summary;

  std::string cur_part = "P1";
  std::string cur_measure;
  bool cur_implicit = false;
  bool in_measure = false;
  bool in_note = false;
  bool in_backup = false;
  bool in_forward = false;
  bool in_attributes = false;
  bool in_time = false;
  bool in_key = false;

  int divisions = 1;
  int beats = 4;
  int beat_type = 4;
  int fifths = 0;
  std::string key_mode = "major";
  bool have_divisions = false;
  bool have_time = false;

  // Per-measure voice accounting
  int cur_pos = 0;
  int last_note_dur = 0;
  int max_pos = 0;
  std::map<std::string, int> voice_pos;
  std::map<std::string, std::vector<std::string>> voice_events;

  // Current note fields
  bool note_is_rest = false;
  bool note_is_chord = false;
  bool note_is_grace = false;
  std::string note_step;
  int note_alter = 0;
  int note_octave = 4;
  int note_dur = 0;
  std::string note_voice = "1";
  int bf_dur = 0;

  int total_measures = 0;
  int total_notes = 0;

  auto flush_measure = [&]() {
    if (!in_measure) return;
    ++total_measures;
    // Expected ticks per measure = divisions * beats * 4 / beat_type
    int expected_num = divisions * beats * 4;
    bool exact_div = (beat_type > 0 && expected_num % beat_type == 0);
    int expected = exact_div ? (expected_num / beat_type) : -1;
    bool is_pickup = cur_implicit || cur_measure == "0";
    bool ok_m = true;
    if (!have_divisions) {
      errors.push_back(cur_part + " M" + cur_measure + ": missing <divisions>");
      ok_m = false;
    } else if (!exact_div) {
      errors.push_back(cur_part + " M" + cur_measure + ": divisions=" + std::to_string(divisions) +
                       " not divisible by beat-type=" + std::to_string(beat_type));
      ok_m = false;
    } else if (have_time) {
      for (const auto& [v, pos] : voice_pos) {
        if (pos != expected) {
          if (is_pickup && pos > 0 && pos < expected) continue;
          errors.push_back(cur_part + " M" + cur_measure + " voice " + v + ": duration " +
                           std::to_string(pos) + " != expected " + std::to_string(expected) +
                           " (div=" + std::to_string(divisions) + ", " +
                           std::to_string(beats) + "/" + std::to_string(beat_type) +
                           ", delta=" + std::to_string(pos - expected) + ")");
          ok_m = false;
        }
      }
      if (voice_pos.empty() && max_pos != expected && !(is_pickup && max_pos < expected)) {
        errors.push_back(cur_part + " M" + cur_measure + ": empty measure (duration 0 != " +
                         std::to_string(expected) + ")");
        ok_m = false;
      }
    }
    if (summary_mode || total_measures <= 24) {
      summary << cur_part << " M" << cur_measure << " (" << beats << "/" << beat_type << ", "
              << fifths_to_key_name(fifths, key_mode) << "):";
      for (const auto& [v, evs] : voice_events) {
        summary << " v" << v << "=[";
        for (size_t k = 0; k < evs.size(); ++k) summary << (k ? ", " : "") << evs[k];
        summary << "]";
      }
      summary << (ok_m ? " OK\n" : " ERR\n");
    }
    voice_pos.clear();
    voice_events.clear();
    cur_pos = 0;
    last_note_dur = 0;
    max_pos = 0;
    in_measure = false;
  };

  for (const auto& t : toks) {
    if (t.kind == XmlToken::Open) {
      stack.push_back(t.name);
      if (t.name == "part") {
        auto it = t.attrs.find("id");
        cur_part = (it != t.attrs.end() ? it->second : "P1");
        have_divisions = false;
        have_time = false;
        divisions = 1; beats = 4; beat_type = 4; fifths = 0; key_mode = "major";
      } else if (t.name == "measure") {
        in_measure = true;
        auto it = t.attrs.find("number");
        cur_measure = (it != t.attrs.end() ? it->second : std::to_string(total_measures + 1));
        auto imp = t.attrs.find("implicit");
        cur_implicit = (imp != t.attrs.end() && imp->second == "yes");
        cur_pos = 0; last_note_dur = 0; max_pos = 0;
        voice_pos.clear(); voice_events.clear();
      } else if (t.name == "attributes") {
        in_attributes = true;
      } else if (t.name == "time" && in_attributes) {
        in_time = true;
      } else if (t.name == "key" && in_attributes) {
        in_key = true;
      } else if (t.name == "note" && in_measure) {
        in_note = true;
        note_is_rest = false; note_is_chord = false; note_is_grace = false;
        note_step.clear(); note_alter = 0; note_octave = 4; note_dur = 0; note_voice = "1";
      } else if (t.name == "rest" && in_note) {
        note_is_rest = true;
      } else if (t.name == "chord" && in_note) {
        note_is_chord = true;
      } else if (t.name == "grace" && in_note) {
        note_is_grace = true;
      } else if (t.name == "backup" && in_measure) {
        in_backup = true; bf_dur = 0;
      } else if (t.name == "forward" && in_measure) {
        in_forward = true; bf_dur = 0;
      }
    } else if (t.kind == XmlToken::SelfClose) {
      if (t.name == "rest" && in_note) note_is_rest = true;
      else if (t.name == "chord" && in_note) note_is_chord = true;
      else if (t.name == "grace" && in_note) note_is_grace = true;
    } else if (t.kind == XmlToken::Close) {
      if (stack.empty() || stack.back() != t.name) {
        errors.push_back("mismatched XML closing tag </" + t.name + "> (expected </" +
                         (stack.empty() ? "EOF" : stack.back()) + ">)");
        break;
      }
      stack.pop_back();
      if (t.name == "attributes") in_attributes = false;
      else if (t.name == "time") { in_time = false; have_time = true; }
      else if (t.name == "key") in_key = false;
      else if (t.name == "note" && in_note) {
        in_note = false;
        ++total_notes;
        if (!note_is_grace) {
          if (note_dur <= 0) {
            errors.push_back(cur_part + " M" + cur_measure + ": note missing positive <duration>");
          }
          if (!note_is_chord) {
            cur_pos += note_dur;
            last_note_dur = note_dur;
            voice_pos[note_voice] += note_dur;
            if (cur_pos > max_pos) max_pos = cur_pos;
          }
        }
        std::string label;
        if (note_is_rest) {
          label = "R";
        } else if (!note_step.empty()) {
          Pitch p;
          p.letter = std::max(0, letter_index(note_step[0]));
          p.alter = note_alter;
          p.octave = note_octave;
          p.has_octave = true;
          label = p.name(true);
        } else {
          label = "?";
        }
        if (note_is_chord && !voice_events[note_voice].empty()) {
          voice_events[note_voice].back() += "+" + label;
        } else {
          std::ostringstream ev;
          ev << label << "(" << note_dur << "/" << divisions << ")";
          voice_events[note_voice].push_back(ev.str());
        }
      } else if (t.name == "backup" && in_backup) {
        in_backup = false;
        cur_pos = std::max(0, cur_pos - bf_dur);
      } else if (t.name == "forward" && in_forward) {
        in_forward = false;
        cur_pos += bf_dur;
        if (cur_pos > max_pos) max_pos = cur_pos;
      } else if (t.name == "measure") {
        flush_measure();
      }
    } else if (t.kind == XmlToken::Text && !stack.empty()) {
      const std::string& parent = stack.back();
      if (in_attributes && parent == "divisions") {
        divisions = std::max(1, std::atoi(t.text.c_str()));
        have_divisions = true;
      } else if (in_time && parent == "beats") {
        beats = std::max(1, std::atoi(t.text.c_str()));
      } else if (in_time && parent == "beat-type") {
        beat_type = std::max(1, std::atoi(t.text.c_str()));
      } else if (in_key && parent == "fifths") {
        fifths = std::atoi(t.text.c_str());
      } else if (in_key && parent == "mode") {
        key_mode = t.text;
      } else if (in_note) {
        if (parent == "step") note_step = t.text;
        else if (parent == "alter") note_alter = std::atoi(t.text.c_str());
        else if (parent == "octave") note_octave = std::atoi(t.text.c_str());
        else if (parent == "duration") note_dur = std::atoi(t.text.c_str());
        else if (parent == "voice") note_voice = t.text;
      } else if ((in_backup || in_forward) && parent == "duration") {
        bf_dur = std::atoi(t.text.c_str());
      }
    }
  }
  if (!stack.empty()) {
    errors.push_back("unclosed XML tag <" + stack.back() + ">");
  }
  if (total_measures == 0 && errors.empty()) {
    errors.push_back("no <measure> elements found");
  }

  std::ostringstream os;
  if (errors.empty()) {
    os << "OK: MusicXML valid (" << total_measures << " measures, " << total_notes << " notes)\n";
  } else {
    os << "ERROR: MusicXML validation failed (" << errors.size() << " issues):\n";
    for (size_t i = 0; i < std::min<size_t>(errors.size(), 16); ++i) {
      os << "  - " << errors[i] << "\n";
    }
  }
  os << summary.str();
  return os.str();
}

// ============================================================================
// 7. ABC NOTATION VALIDATOR & ABC -> MUSICXML 4.0 CONVERTER
// ============================================================================
struct AbcNote {
  bool is_rest = false;
  std::vector<Pitch> pitches; // 1 for note, >1 for chord [CEG]
  int num = 1;                // duration in units of L: (num/den)
  int den = 1;
};

struct AbcScore {
  std::string title = "Untitled";
  int beats = 4;
  int beat_type = 4;
  int l_num = 1;
  int l_den = 8;
  int fifths = 0;
  std::string mode = "major";
  std::array<int, 7> key_alters{0,0,0,0,0,0,0};
  std::vector<std::vector<AbcNote>> measures;
};

static bool parse_key_sig_abc(std::string_view kstr, int* fifths, std::string* mode,
                              std::array<int, 7>* alters) {
  std::string s = trim(kstr);
  if (s.empty()) return false;
  bool is_min = false;
  std::string low = to_lower(s);
  if (low.find("min") != std::string::npos || (s.size() >= 2 && s.back() == 'm')) {
    is_min = true;
  }
  Pitch root;
  size_t pos = 0;
  if (!parse_pitch_prefix(s, &root, &pos, false)) return false;
  root.octave = 4;
  static constexpr int kMajSteps[7] = {0,2,4,5,7,9,11};
  static constexpr int kMinSteps[7] = {0,2,3,5,7,8,10};
  const int* st = is_min ? kMinSteps : kMajSteps;
  alters->fill(0);
  int f = 0;
  for (int i = 0; i < 7; ++i) {
    Pitch p = spell_interval(root, i, st[i]);
    (*alters)[p.letter] = p.alter;
    f += p.alter;
  }
  *fifths = f;
  *mode = is_min ? "minor" : "major";
  return true;
}

static bool parse_abc_score(std::string_view src, AbcScore* out, std::vector<std::string>* errs) {
  std::istringstream is{std::string(src)};
  std::string line;
  std::string body;
  bool has_l = false;
  while (std::getline(is, line)) {
    std::string t = trim(line);
    if (t.empty() || t[0] == '%') continue;
    if (t.size() >= 2 && t[1] == ':' && std::isalpha(static_cast<unsigned char>(t[0]))) {
      char field = t[0];
      std::string val = trim(t.substr(2));
      if (field == 'T') out->title = val;
      else if (field == 'M') {
        if (val == "C") { out->beats = 4; out->beat_type = 4; }
        else if (val == "C|") { out->beats = 2; out->beat_type = 2; }
        else {
          size_t sl = val.find('/');
          if (sl != std::string::npos) {
            out->beats = std::max(1, std::atoi(val.substr(0, sl).c_str()));
            out->beat_type = std::max(1, std::atoi(val.substr(sl + 1).c_str()));
          }
        }
      } else if (field == 'L') {
        size_t sl = val.find('/');
        if (sl != std::string::npos) {
          out->l_num = std::max(1, std::atoi(val.substr(0, sl).c_str()));
          out->l_den = std::max(1, std::atoi(val.substr(sl + 1).c_str()));
          has_l = true;
        }
      } else if (field == 'K') {
        if (!parse_key_sig_abc(val, &out->fifths, &out->mode, &out->key_alters)) {
          errs->push_back("unrecognized ABC key K:" + val);
        }
      }
    } else {
      body += ' ';
      body += t;
    }
  }
  if (!has_l) {
    // Standard ABC default L: 1/8 if meter >= 3/4, else 1/16
    out->l_num = 1;
    out->l_den = (out->beats * 4 >= out->beat_type * 3) ? 8 : 16;
  }

  std::vector<AbcNote> cur_m;
  std::array<int, 7> bar_alters = out->key_alters;
  int tuplet_rem = 0;
  int tuplet_num = 1, tuplet_den = 1;

  auto parse_dur = [&](size_t& p, int& dn, int& dd) {
    dn = 1; dd = 1;
    if (p < body.size() && std::isdigit(static_cast<unsigned char>(body[p]))) {
      int v = 0;
      while (p < body.size() && std::isdigit(static_cast<unsigned char>(body[p]))) {
        v = v * 10 + (body[p++] - '0');
      }
      if (v > 0) dn = v;
    }
    while (p < body.size() && body[p] == '/') {
      ++p;
      if (p < body.size() && std::isdigit(static_cast<unsigned char>(body[p]))) {
        int v = 0;
        while (p < body.size() && std::isdigit(static_cast<unsigned char>(body[p]))) {
          v = v * 10 + (body[p++] - '0');
        }
        if (v > 0) dd *= v;
      } else {
        dd *= 2;
      }
    }
  };

  auto parse_one_pitch = [&](size_t& p, Pitch* out_p) -> bool {
    bool has_acc = false;
    int acc = 0;
    while (p < body.size() && (body[p] == '^' || body[p] == '_' || body[p] == '=')) {
      has_acc = true;
      if (body[p] == '^') ++acc;
      else if (body[p] == '_') --acc;
      else if (body[p] == '=') acc = 0;
      ++p;
    }
    if (p >= body.size()) return false;
    char ch = body[p];
    int li = letter_index(ch);
    if (li < 0) return false;
    ++p;
    int oct = std::islower(static_cast<unsigned char>(ch)) ? 5 : 4;
    while (p < body.size() && (body[p] == '\'' || body[p] == ',')) {
      if (body[p] == '\'') ++oct;
      else --oct;
      ++p;
    }
    if (has_acc) bar_alters[li] = acc;
    out_p->letter = li;
    out_p->alter = bar_alters[li];
    out_p->octave = oct;
    out_p->has_octave = true;
    return true;
  };

  size_t p = 0;
  while (p < body.size()) {
    char c = body[p];
    if (std::isspace(static_cast<unsigned char>(c)) || c == '-' || c == '~') {
      ++p;
      continue;
    }
    // Skip quoted chord annotations like "Cmaj7"
    if (c == '"') {
      size_t q = body.find('"', p + 1);
      p = (q == std::string::npos) ? body.size() : q + 1;
      continue;
    }
    // Bar lines |, ||, |], :|, |:
    if (c == '|' || (c == ':' && p + 1 < body.size() && body[p + 1] == '|')) {
      if (!cur_m.empty()) {
        out->measures.push_back(std::move(cur_m));
        cur_m.clear();
      }
      bar_alters = out->key_alters;
      while (p < body.size() && (body[p] == '|' || body[p] == ':' || body[p] == ']')) ++p;
      continue;
    }
    // Tuplets (3
    if (c == '(' && p + 1 < body.size() && std::isdigit(static_cast<unsigned char>(body[p + 1]))) {
      int k = body[p + 1] - '0';
      p += 2;
      if (k == 3) { tuplet_rem = 3; tuplet_num = 2; tuplet_den = 3; }
      else if (k == 2) { tuplet_rem = 2; tuplet_num = 3; tuplet_den = 2; }
      continue;
    }
    if (c == '(' || c == ')') { ++p; continue; }

    // Rest z / Z
    if (c == 'z' || c == 'x') {
      ++p;
      AbcNote n;
      n.is_rest = true;
      parse_dur(p, n.num, n.den);
      if (tuplet_rem > 0) { n.num *= tuplet_num; n.den *= tuplet_den; --tuplet_rem; }
      cur_m.push_back(std::move(n));
      continue;
    }
    // Chord [CEG]2
    if (c == '[') {
      ++p;
      AbcNote n;
      while (p < body.size() && body[p] != ']') {
        if (std::isspace(static_cast<unsigned char>(body[p]))) { ++p; continue; }
        Pitch pt;
        if (!parse_one_pitch(p, &pt)) { ++p; continue; }
        int dummy_n = 1, dummy_d = 1;
        parse_dur(p, dummy_n, dummy_d);
        n.pitches.push_back(pt);
      }
      if (p < body.size() && body[p] == ']') ++p;
      parse_dur(p, n.num, n.den);
      if (tuplet_rem > 0) { n.num *= tuplet_num; n.den *= tuplet_den; --tuplet_rem; }
      if (!n.pitches.empty()) cur_m.push_back(std::move(n));
      continue;
    }
    // Single note
    if (c == '^' || c == '_' || c == '=' || letter_index(c) >= 0) {
      Pitch pt;
      if (!parse_one_pitch(p, &pt)) { ++p; continue; }
      AbcNote n;
      n.pitches.push_back(pt);
      parse_dur(p, n.num, n.den);
      if (tuplet_rem > 0) { n.num *= tuplet_num; n.den *= tuplet_den; --tuplet_rem; }
      cur_m.push_back(std::move(n));
      continue;
    }
    ++p;
  }
  if (!cur_m.empty()) out->measures.push_back(std::move(cur_m));
  if (out->measures.empty()) errs->push_back("no notes/measures found in ABC input");
  return errs->empty();
}

static std::string handle_abc(std::string_view src, bool emit_mxml) {
  AbcScore sc;
  std::vector<std::string> errs;
  parse_abc_score(src, &sc, &errs);

  // Use divisions = 24 (handles 8th, 16th, 32nd, triplets cleanly in whole ticks per quarter)
  const int divisions = 24;
  // Expected ticks per measure = divisions * beats * 4 / beat_type
  const int exp_ticks = (divisions * sc.beats * 4) / sc.beat_type;
  // Unit ticks per L: note = divisions * 4 * l_num / l_den
  for (size_t mi = 0; mi < sc.measures.size(); ++mi) {
    int sum_num = 0;
    int sum_den = 1;
    for (const auto& n : sc.measures[mi]) {
      // fraction = (4 * l_num * n.num) / (l_den * n.den) quarter notes
      int fn = 4 * sc.l_num * n.num;
      int fd = sc.l_den * n.den;
      int g = std::gcd(fn, fd);
      fn /= g; fd /= g;
      int l = std::lcm(sum_den, fd);
      sum_num = sum_num * (l / sum_den) + fn * (l / fd);
      sum_den = l;
      int g2 = std::gcd(sum_num, sum_den);
      sum_num /= g2; sum_den /= g2;
    }
    // Compare sum_num / sum_den quarter notes vs (beats * 4) / beat_type quarter notes
    int lhs = sum_num * sc.beat_type;
    int rhs = sc.beats * 4 * sum_den;
    bool is_pickup = (mi == 0 && lhs < rhs);
    if (lhs != rhs && !is_pickup) {
      errs.push_back("M" + std::to_string(mi + 1) + ": duration " + std::to_string(sum_num) +
                     "/" + std::to_string(sum_den) + " quarters != expected " +
                     std::to_string(sc.beats * 4) + "/" + std::to_string(sc.beat_type) +
                     " (" + std::to_string(sc.beats) + "/" + std::to_string(sc.beat_type) + ")");
    }
  }

  if (!emit_mxml) {
    std::ostringstream os;
    if (errs.empty()) {
      os << "OK: ABC valid (" << sc.measures.size() << " measures, "
         << sc.beats << "/" << sc.beat_type << ", L:" << sc.l_num << "/" << sc.l_den
         << ", key=" << fifths_to_key_name(sc.fifths, sc.mode) << ")";
    } else {
      os << "ERROR: ABC validation failed (" << errs.size() << " issues):\n";
      for (const auto& e : errs) os << "  - " << e << "\n";
    }
    return os.str();
  }

  if (!errs.empty()) {
    std::ostringstream os;
    os << "ERROR: cannot convert invalid ABC to MusicXML:\n";
    for (const auto& e : errs) os << "  - " << e << "\n";
    return os.str();
  }

  auto dur_to_type = [&](int ticks) -> const char* {
    if (ticks >= divisions * 4) return "whole";
    if (ticks >= divisions * 2) return "half";
    if (ticks >= divisions) return "quarter";
    if (ticks * 2 >= divisions) return "eighth";
    if (ticks * 4 >= divisions) return "16th";
    return "32nd";
  };

  std::ostringstream xml;
  xml << "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
      << "<score-partwise version=\"4.0\">\n"
      << "  <work><work-title>" << sc.title << "</work-title></work>\n"
      << "  <part-list><score-part id=\"P1\"><part-name>Part 1</part-name></score-part></part-list>\n"
      << "  <part id=\"P1\">\n";
  for (size_t mi = 0; mi < sc.measures.size(); ++mi) {
    int m_ticks = 0;
    for (const auto& n : sc.measures[mi]) {
      m_ticks += (divisions * 4 * sc.l_num * n.num) / (sc.l_den * n.den);
    }
    bool pickup = (mi == 0 && m_ticks < exp_ticks);
    xml << "    <measure number=\"" << (pickup ? 0 : static_cast<int>(mi + 1)) << "\""
        << (pickup ? " implicit=\"yes\"" : "") << ">\n";
    if (mi == 0) {
      xml << "      <attributes>\n"
          << "        <divisions>" << divisions << "</divisions>\n"
          << "        <key><fifths>" << sc.fifths << "</fifths><mode>" << sc.mode << "</mode></key>\n"
          << "        <time><beats>" << sc.beats << "</beats><beat-type>" << sc.beat_type << "</beat-type></time>\n"
          << "        <clef><sign>G</sign><line>2</line></clef>\n"
          << "      </attributes>\n";
    }
    for (const auto& n : sc.measures[mi]) {
      int ticks = std::max(1, (divisions * 4 * sc.l_num * n.num) / (sc.l_den * n.den));
      if (n.is_rest) {
        xml << "      <note><rest/><duration>" << ticks << "</duration><voice>1</voice><type>"
            << dur_to_type(ticks) << "</type></note>\n";
      } else {
        for (size_t pi = 0; pi < n.pitches.size(); ++pi) {
          const auto& pt = n.pitches[pi];
          xml << "      <note>";
          if (pi > 0) xml << "<chord/>";
          xml << "<pitch><step>" << kLetterChar[pt.letter] << "</step>";
          if (pt.alter != 0) xml << "<alter>" << pt.alter << "</alter>";
          xml << "<octave>" << pt.octave << "</octave></pitch>"
              << "<duration>" << ticks << "</duration><voice>1</voice><type>"
              << dur_to_type(ticks) << "</type></note>\n";
        }
      }
    }
    xml << "    </measure>\n";
  }
  xml << "  </part>\n</score-partwise>";
  return xml.str();
}

} // namespace

MusicCoprocessor::MusicCoprocessor(MusicConfig cfg) : cfg_(std::move(cfg)) {}

CoResult MusicCoprocessor::execute(const CoRequest& req, CancelFlag& cancel_flag) {
  if (cancel_flag.load(std::memory_order_relaxed)) {
    return CoResult::fail(ErrorCode::Cancelled);
  }
  if (req.query.size() > cfg_.max_input_bytes) {
    return CoResult::fail(ErrorCode::LimitExceeded);
  }

  std::string body = trim(req.query);
  if (body.empty()) {
    return CoResult::fail(ErrorCode::InvalidQuery);
  }

  // Extract first word as command
  size_t sp = 0;
  while (sp < body.size() && !std::isspace(static_cast<unsigned char>(body[sp]))) ++sp;
  std::string cmd = to_lower(body.substr(0, sp));
  std::string_view rest = (sp < body.size()) ? std::string_view(body).substr(sp) : std::string_view{};
  std::string rest_trimmed = trim(rest);

  std::string out;
  if (cmd == "chord") out = handle_chord(rest_trimmed);
  else if (cmd == "analyze" || cmd == "analyse") out = handle_analyze(rest_trimmed);
  else if (cmd == "scale") out = handle_scale(rest_trimmed);
  else if (cmd == "key") out = handle_key(rest_trimmed);
  else if (cmd == "interval") out = handle_interval(rest_trimmed);
  else if (cmd == "transpose") out = handle_transpose(rest_trimmed);
  else if (cmd == "satb" || cmd == "voicelead") out = handle_satb(rest_trimmed);
  else if (cmd == "verify_mxml" || cmd == "mxml_verify" || cmd == "musicxml") out = handle_mxml(rest_trimmed, false);
  else if (cmd == "mxml_summary" || cmd == "read_mxml") out = handle_mxml(rest_trimmed, true);
  else if (cmd == "verify_abc" || cmd == "abc_verify") out = handle_abc(rest_trimmed, false);
  else if (cmd == "abc2mxml") out = handle_abc(rest_trimmed, true);
  else {
    return CoResult::fail(ErrorCode::InvalidQuery);
  }

  if (out.size() > cfg_.max_output_bytes) {
    out.resize(cfg_.max_output_bytes);
    out += "\n...[truncated]";
  }
  return CoResult::ok(std::move(out));
}

} // namespace coproc
