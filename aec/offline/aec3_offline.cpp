// Offline AEC3 (webrtc-audio-processing 1.3) on recorded mic + reference.
//   aec3_offline mic.wav ref.wav out.wav [linear.wav|-] [key=value ...]
// WAVs: mono float32 48 kHz (44-byte header, as written by aec/live.py).
// out.wav    = full AEC3 output (linear filter + suppressor), 48 kHz
// linear.wav = linear-filter-only output (16 kHz: AEC3 only exports the lowest band)
// Keys: see table in main(). Example: nt.hf.et=0.3 dn.snr=10
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <map>
#include <memory>
#include <string>
#include <vector>
#include "api/audio/echo_canceller3_config.h"
#include "api/audio/echo_control.h"
#include "modules/audio_processing/aec3/echo_canceller3.h"
#include "modules/audio_processing/include/audio_processing.h"

static std::vector<float> read_wav(const char* p, int* channels = nullptr) {
  FILE* f = fopen(p, "rb");
  if (!f) { perror(p); exit(1); }
  uint16_t ch = 1; fseek(f, 22, SEEK_SET); if (fread(&ch, 2, 1, f) != 1) exit(1);
  if (channels) *channels = ch; else if (ch != 1) { fprintf(stderr, "%s must be mono\n", p); exit(1); }
  fseek(f, 0, SEEK_END); long n = (ftell(f) - 44) / 4; fseek(f, 44, SEEK_SET);
  std::vector<float> x(n);
  if (fread(x.data(), 4, n, f) != (size_t)n) { fprintf(stderr, "short read %s\n", p); exit(1); }
  fclose(f); return x;
}
static void write_wav(const char* p, const std::vector<float>& x, int sr) {
  FILE* f = fopen(p, "wb"); if (!f) { perror(p); exit(1); }
  uint32_t n = x.size() * 4, v;
  fwrite("RIFF", 1, 4, f); v = 36 + n; fwrite(&v, 4, 1, f); fwrite("WAVEfmt ", 1, 8, f);
  v = 16; fwrite(&v, 4, 1, f); uint16_t fmt = 3, ch = 1; fwrite(&fmt, 2, 1, f); fwrite(&ch, 2, 1, f);
  v = sr; fwrite(&v, 4, 1, f); v = sr * 4; fwrite(&v, 4, 1, f);
  uint16_t ba = 4, bits = 32; fwrite(&ba, 2, 1, f); fwrite(&bits, 2, 1, f);
  fwrite("data", 1, 4, f); fwrite(&n, 4, 1, f); fwrite(x.data(), 4, x.size(), f); fclose(f);
}

struct Factory : webrtc::EchoControlFactory {
  webrtc::EchoCanceller3Config cfg;
  std::unique_ptr<webrtc::EchoControl> Create(int sr, int nr, int nc) override {
    return std::make_unique<webrtc::EchoCanceller3>(cfg, sr, nr, nc);
  }
};

int main(int argc, char** argv) {
  if (argc < 4) { fprintf(stderr, "usage: %s mic.wav ref.wav out.wav [linear.wav|-] [k=v ...]\n", argv[0]); return 1; }
  auto fac = std::make_unique<Factory>();
  auto& c = fac->cfg;
  c.filter.export_linear_aec_output = true;
  auto& s = c.suppressor;
  std::map<std::string, float*> fl = {
    {"nt.lf.et", &s.normal_tuning.mask_lf.enr_transparent}, {"nt.lf.es", &s.normal_tuning.mask_lf.enr_suppress},
    {"nt.lf.emr", &s.normal_tuning.mask_lf.emr_transparent},
    {"nt.hf.et", &s.normal_tuning.mask_hf.enr_transparent}, {"nt.hf.es", &s.normal_tuning.mask_hf.enr_suppress},
    {"nt.hf.emr", &s.normal_tuning.mask_hf.emr_transparent},
    {"ne.lf.et", &s.nearend_tuning.mask_lf.enr_transparent}, {"ne.lf.es", &s.nearend_tuning.mask_lf.enr_suppress},
    {"ne.hf.et", &s.nearend_tuning.mask_hf.enr_transparent}, {"ne.hf.es", &s.nearend_tuning.mask_hf.enr_suppress},
    {"nt.maxinc", &s.normal_tuning.max_inc_factor}, {"nt.maxdec", &s.normal_tuning.max_dec_factor_lf},
    {"dn.enr", &s.dominant_nearend_detection.enr_threshold},
    {"dn.enr_exit", &s.dominant_nearend_detection.enr_exit_threshold},
    {"dn.snr", &s.dominant_nearend_detection.snr_threshold},
    {"hb.enr", &s.high_bands_suppression.enr_threshold},
    {"hb.maxgain", &s.high_bands_suppression.max_gain_during_echo},
    {"ep.gain", &c.ep_strength.default_gain}, {"ep.len", &c.ep_strength.default_len},
  };
  std::map<std::string, int*> il = {
    {"f.len", nullptr},  // all four filter lengths, blocks of 4 ms (64 samples @ 16 kHz); default 13
    {"dn.hold", &s.dominant_nearend_detection.hold_duration},
    {"dn.trigger", &s.dominant_nearend_detection.trigger_threshold},
  };
  std::map<std::string, bool*> bl = {
    {"subband", &s.use_subband_nearend_detection}, {"ep.bounded", &c.ep_strength.bounded_erl},
    {"ep.saturate", &c.ep_strength.echo_can_saturate},
  };
  bool stereo = false;
  for (int i = 5; i < argc; i++) {
    std::string a = argv[i]; auto eq = a.find('=');
    std::string k = a.substr(0, eq), v = a.substr(eq + 1);
    if (fl.count(k)) *fl[k] = atof(v.c_str());
    else if (k == "f.len") {
      size_t n = atoi(v.c_str());
      c.filter.refined.length_blocks = c.filter.coarse.length_blocks = n;
      c.filter.refined_initial.length_blocks = c.filter.coarse_initial.length_blocks = n;
    }
    else if (k == "stereo") stereo = (v == "1");  // stereo render path (else APM downmixes the reference)
    else if (k == "f.rate") c.filter.coarse.rate = atof(v.c_str());
    else if (k == "f.leak") c.filter.refined.leakage_converged = atof(v.c_str());
    else if (k == "f.nolinear") c.filter.use_linear_filter = false;
    else if (il.count(k)) *il[k] = atoi(v.c_str());
    else if (bl.count(k)) *bl[k] = (v == "1" || v == "true");
    else { fprintf(stderr, "unknown key %s\n", k.c_str()); return 1; }
  }
  auto apm = webrtc::AudioProcessingBuilder().SetEchoControlFactory(std::move(fac)).Create();
  webrtc::AudioProcessing::Config pc;
  pc.echo_canceller.enabled = true;
  pc.echo_canceller.export_linear_aec_output = true;
  pc.high_pass_filter.enabled = true;
  pc.pipeline.multi_channel_render = stereo;
  pc.noise_suppression.enabled = false;
  pc.gain_controller1.enabled = false;
  pc.gain_controller2.enabled = false;
  apm->ApplyConfig(pc);
  const int SR = 48000, F = 480;
  int rch = 1;
  auto mic = read_wav(argv[1]), ref = read_wav(argv[2], &rch);
  webrtc::StreamConfig sc(SR, 1), rc(SR, rch);
  size_t n = std::min(mic.size(), ref.size() / rch) / F;
  std::vector<float> out(n * F), lin(n * 160);
  std::array<float, 160> lb[1];
  for (size_t i = 0; i < n; i++) {
    std::vector<float> rd[2] = {std::vector<float>(F), std::vector<float>(F)};
    std::vector<float> ro[2] = {std::vector<float>(F), std::vector<float>(F)};
    for (int j = 0; j < F; j++) for (int c2 = 0; c2 < rch; c2++) rd[c2][j] = ref[(i * F + j) * rch + c2];
    const float* rin[2] = {rd[0].data(), rd[1].data()}; float* rout[2] = {ro[0].data(), ro[1].data()};
    apm->ProcessReverseStream(rin, rc, rc, rout);
    const float* min[1] = {mic.data() + i * F}; float* mout[1] = {out.data() + i * F};
    apm->ProcessStream(min, sc, sc, mout);
    if (apm->GetLinearAecOutput(lb)) for (int j = 0; j < 160; j++) lin[i * 160 + j] = lb[0][j] / 32768.f;
  }
  write_wav(argv[3], out, SR);
  if (argc > 4 && strcmp(argv[4], "-")) write_wav(argv[4], lin, 16000);
  return 0;
}
