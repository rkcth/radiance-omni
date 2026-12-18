// OMNI-ONLY — DO NOT UPSTREAM
// coproc_proto — unit tests for Co-Processor #8 (<music>) symbolic music engine.
// SPDX-License-Identifier: Apache-2.0
#include "test_common.hpp"

#include <coproc/bus.hpp>
#include <coproc/music_coproc.hpp>
#include <coproc/register_store.hpp>
#include <coproc/stream_parser.hpp>

#include <memory>
#include <string>

using namespace coproc;

namespace {

CoResult run_music(const std::string& q, MusicConfig cfg = {}) {
  MusicCoprocessor m(cfg);
  CoRequest req;
  req.tag = "music";
  req.query = q;
  CancelFlag cancel{false};
  return m.execute(req, cancel);
}

} // namespace

TEST(music_chords_scales_keys_intervals_and_transposition) {
  auto c1 = run_music("chord Dbmaj7");
  CHECK_EQ(c1.error, ErrorCode::Ok);
  CHECK(c1.payload.find("Notes: Db F Ab C") != std::string::npos);

  auto c2 = run_music("chord F#m7b5");
  CHECK_EQ(c2.error, ErrorCode::Ok);
  CHECK(c2.payload.find("Notes: F# A C E") != std::string::npos);

  auto c3 = run_music("chord Bb7b9/D");
  CHECK_EQ(c3.error, ErrorCode::Ok);
  CHECK(c3.payload.find("Notes: Bb D F Ab Cb") != std::string::npos);
  CHECK(c3.payload.find("Bass: D") != std::string::npos);

  auto s1 = run_music("scale Eb dorian");
  CHECK_EQ(s1.error, ErrorCode::Ok);
  CHECK(s1.payload.find("Eb F Gb Ab Bb C Db") != std::string::npos);

  auto k1 = run_music("key Ab major");
  CHECK_EQ(k1.error, ErrorCode::Ok);
  CHECK(k1.payload.find("4b (Bb Eb Ab Db)") != std::string::npos);
  CHECK(k1.payload.find("Relative: F minor") != std::string::npos);

  auto iv = run_music("interval C4 F#4");
  CHECK_EQ(iv.error, ErrorCode::Ok);
  CHECK(iv.payload.find("A4 (6 semitones, inversion d5)") != std::string::npos);

  auto an = run_music("analyze F#3 A3 C4 D4 in G major");
  CHECK_EQ(an.error, ErrorCode::Ok);
  CHECK(an.payload.find("D7/F#") != std::string::npos);
  CHECK(an.payload.find("V65 in G major") != std::string::npos);

  auto tr = run_music("transpose C Bb | Cmaj7 Am7 Dm7 G7/B");
  CHECK_EQ(tr.error, ErrorCode::Ok);
  CHECK_EQ(tr.payload, std::string("Bbmaj7 Gm7 Cm7 F7/A"));
}

TEST(music_satb_voice_leading_validation) {
  // Clean authentic cadence in C major: IV -> V -> I (contrary motion against bass, zero parallels)
  auto ok = run_music("satb A4 F4 C4 F3 ; G4 D4 B3 G3 ; G4 E4 C4 C3");
  CHECK_EQ(ok.error, ErrorCode::Ok);
  CHECK(ok.payload.find("OK: clean 4-part voice-leading") != std::string::npos);

  // Deliberate parallel fifths (C3-G3 -> D3-A3) and parallel octaves (C3-C5 -> D3-D5)
  auto bad = run_music("satb C5 E4 G3 C3 ; D5 F4 A3 D3");
  CHECK_EQ(bad.error, ErrorCode::Ok);
  CHECK(bad.payload.find("parallel 5ths (T-B)") != std::string::npos);
  CHECK(bad.payload.find("parallel 8ves/unisons (S-B)") != std::string::npos);
}

TEST(music_musicxml_and_abc_validation_and_roundtrip) {
  const std::string abc =
      "X:1\nT:Ode\nM:4/4\nL:1/4\nK:G\nB B c d | d c B A | G G A B | B3/2 A/2 A2 |\n";
  auto vabc = run_music("verify_abc\n" + abc);
  CHECK_EQ(vabc.error, ErrorCode::Ok);
  CHECK(vabc.payload.find("OK: ABC valid (4 measures, 4/4") != std::string::npos);

  // Convert ABC -> MusicXML 4.0 and verify the emitted MusicXML!
  auto conv = run_music("abc2mxml\n" + abc);
  CHECK_EQ(conv.error, ErrorCode::Ok);
  CHECK(conv.payload.find("<score-partwise version=\"4.0\">") != std::string::npos);
  CHECK(conv.payload.find("<fifths>1</fifths>") != std::string::npos);

  auto vmxml = run_music("verify_mxml\n" + conv.payload);
  CHECK_EQ(vmxml.error, ErrorCode::Ok);
  CHECK(vmxml.payload.find("OK: MusicXML valid (4 measures, 15 notes)") != std::string::npos);

  // Deliberate rhythmic bar error in MusicXML (only 3 beats in 4/4!)
  const std::string bad_mxml =
      "<score-partwise version=\"4.0\"><part id=\"P1\"><measure number=\"1\">"
      "<attributes><divisions>2</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>"
      "<note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice></note>"
      "<note><pitch><step>E</step><octave>4</octave></pitch><duration>2</duration><voice>1</voice></note>"
      "</measure></part></score-partwise>";
  auto bad = run_music("verify_mxml\n" + bad_mxml);
  CHECK_EQ(bad.error, ErrorCode::Ok);
  CHECK(bad.payload.find("ERROR: MusicXML validation failed") != std::string::npos);
  CHECK(bad.payload.find("duration 6 != expected 8") != std::string::npos);

  // End-to-end StreamParser raw-body pass-through with XML tags inside <music>...</music>
  CoprocBus bus;
  RegisterStore regs;
  CHECK(bus.register_coprocessor(std::make_shared<MusicCoprocessor>()));
  ParserConfig pcfg;
  pcfg.enabled_tags = {"music"};
  StreamParser parser(bus, regs, nullptr, pcfg);
  parser.set_stream("s_music", "t1");

  bool done = false;
  for (const auto& ev : parser.push(Token{"<think><music>verify_mxml\n" + conv.payload + "</music></think>",
                                          TokenOrigin::ModelSampled})) {
    if (ev.kind == ParserEvent::Kind::CallDone) {
      done = true;
      CHECK_EQ(ev.tag, std::string("music"));
      CHECK_EQ(ev.error, ErrorCode::Ok);
      CHECK(ev.outcome.payload.find("OK: MusicXML valid") != std::string::npos);
    }
  }
  CHECK(done);
}
