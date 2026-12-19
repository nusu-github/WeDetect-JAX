// Pure C++20 tokenizers for zero-Python Direct PJRT GPU execution:
//   1. Qwen3VLTokenizer: Byte-Level BPE + special tokens + ChatML Referring prompt builder
//   2. XLMRobertaTokenizer: SentencePiece Metaspace + Unigram Viterbi DP
// Zero Python, Rust, ICU, or HuggingFace runtime dependencies.

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace wedetect_cpp {

// --------------------------------------------------------------------------- //
//  UTF-8 & JSON Unescape Helpers                                              //
// --------------------------------------------------------------------------- //

struct Utf8Char {
  uint32_t cp = 0;
  size_t byte_offset = 0;
  size_t byte_len = 0;
};

inline void append_utf8(std::string& out, uint32_t cp) {
  if (cp <= 0x7FU) {
    out.push_back(static_cast<char>(cp));
  } else if (cp <= 0x7FFU) {
    out.push_back(static_cast<char>(0xC0U | (cp >> 6)));
    out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
  } else if (cp <= 0xFFFFU) {
    out.push_back(static_cast<char>(0xE0U | (cp >> 12)));
    out.push_back(static_cast<char>(0x80U | ((cp >> 6) & 0x3FU)));
    out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
  } else {
    out.push_back(static_cast<char>(0xF0U | (cp >> 18)));
    out.push_back(static_cast<char>(0x80U | ((cp >> 12) & 0x3FU)));
    out.push_back(static_cast<char>(0x80U | ((cp >> 6) & 0x3FU)));
    out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
  }
}

inline std::vector<Utf8Char> decode_utf8_spans(const std::string& s) {
  std::vector<Utf8Char> out;
  out.reserve(s.size());
  size_t i = 0;
  while (i < s.size()) {
    const uint8_t b0 = static_cast<uint8_t>(s[i]);
    uint32_t cp = 0;
    size_t len = 1;
    if ((b0 & 0x80U) == 0) {
      cp = b0;
      len = 1;
    } else if ((b0 & 0xE0U) == 0xC0U && i + 1 < s.size()) {
      cp = ((b0 & 0x1FU) << 6) | (static_cast<uint8_t>(s[i + 1]) & 0x3FU);
      len = 2;
    } else if ((b0 & 0xF0U) == 0xE0U && i + 2 < s.size()) {
      cp = ((b0 & 0x0FU) << 12) | ((static_cast<uint8_t>(s[i + 1]) & 0x3FU) << 6) |
           (static_cast<uint8_t>(s[i + 2]) & 0x3FU);
      len = 3;
    } else if ((b0 & 0xF8U) == 0xF0U && i + 3 < s.size()) {
      cp = ((b0 & 0x07U) << 18) | ((static_cast<uint8_t>(s[i + 1]) & 0x3FU) << 12) |
           ((static_cast<uint8_t>(s[i + 2]) & 0x3FU) << 6) |
           (static_cast<uint8_t>(s[i + 3]) & 0x3FU);
      len = 4;
    } else {
      cp = b0;
      len = 1;
    }
    out.push_back(Utf8Char{cp, i, len});
    i += len;
  }
  return out;
}

inline std::string read_text_file(const std::string& path) {
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs) throw std::runtime_error("Failed to open tokenizer file: " + path);
  const std::streamoff sz = ifs.tellg();
  if (sz < 0) throw std::runtime_error("Failed to determine tokenizer file size: " + path);
  ifs.seekg(0, std::ios::beg);
  std::string buf(static_cast<size_t>(sz), '\0');
  if (sz > 0 && !ifs.read(buf.data(), sz)) {
    throw std::runtime_error("Failed to read tokenizer file: " + path);
  }
  return buf;
}

inline uint32_t parse_hex4(const std::string& s, size_t pos) {
  if (pos + 4 > s.size()) throw std::runtime_error("Truncated \\uXXXX escape");
  uint32_t v = 0;
  for (size_t k = 0; k < 4; ++k) {
    char c = s[pos + k];
    v <<= 4;
    if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
    else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
    else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
    else throw std::runtime_error("Invalid hex digit in \\uXXXX");
  }
  return v;
}

inline std::string parse_json_string(const std::string& src, size_t& pos) {
  while (pos < src.size() && (src[pos] == ' ' || src[pos] == '\n' || src[pos] == '\r' ||
                              src[pos] == '\t' || src[pos] == ',')) {
    ++pos;
  }
  if (pos >= src.size() || src[pos] != '"') {
    throw std::runtime_error("JSON parse error: expected '\"' at pos " + std::to_string(pos));
  }
  ++pos;
  std::string out;
  while (pos < src.size()) {
    char c = src[pos++];
    if (c == '"') return out;
    if (c == '\\') {
      if (pos >= src.size()) throw std::runtime_error("Truncated JSON escape");
      char esc = src[pos++];
      switch (esc) {
        case '"': out.push_back('"'); break;
        case '\\': out.push_back('\\'); break;
        case '/': out.push_back('/'); break;
        case 'b': out.push_back('\b'); break;
        case 'f': out.push_back('\f'); break;
        case 'n': out.push_back('\n'); break;
        case 'r': out.push_back('\r'); break;
        case 't': out.push_back('\t'); break;
        case 'u': {
          uint32_t u1 = parse_hex4(src, pos);
          pos += 4;
          if (u1 >= 0xD800U && u1 <= 0xDBFFU && pos + 6 <= src.size() && src[pos] == '\\' &&
              src[pos + 1] == 'u') {
            uint32_t u2 = parse_hex4(src, pos + 2);
            if (u2 >= 0xDC00U && u2 <= 0xDFFFU) {
              pos += 6;
              uint32_t cp = 0x10000U + (((u1 - 0xD800U) << 10) | (u2 - 0xDC00U));
              append_utf8(out, cp);
              break;
            }
          }
          append_utf8(out, u1);
          break;
        }
        default: out.push_back(esc); break;
      }
    } else {
      out.push_back(c);
    }
  }
  throw std::runtime_error("Unterminated JSON string");
}

// --------------------------------------------------------------------------- //
//  Unicode Character Classes for Qwen3-VL Pretokenizer                        //
// --------------------------------------------------------------------------- //

inline bool cp_is_newline(uint32_t cp) { return cp == '\r' || cp == '\n'; }

inline bool cp_is_space(uint32_t cp) {
  if (cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f') return true;
  if (cp == 0x0085U || cp == 0x00A0U || cp == 0x1680U || cp == 0x2028U || cp == 0x2029U ||
      cp == 0x202FU || cp == 0x205FU || cp == 0x3000U) {
    return true;
  }
  return (cp >= 0x2000U && cp <= 0x200AU);
}

inline bool cp_is_number(uint32_t cp) {
  if (cp >= '0' && cp <= '9') return true;
  if (cp == 0x00B2U || cp == 0x00B3U || cp == 0x00B9U || (cp >= 0x00BCU && cp <= 0x00BEU)) {
    return true;
  }
  if (cp >= 0x0660U && cp <= 0x0669U) return true;
  if (cp >= 0x06F0U && cp <= 0x06F9U) return true;
  if (cp >= 0x2070U && cp <= 0x2079U) return true;
  if (cp >= 0x2080U && cp <= 0x2089U) return true;
  if (cp >= 0x2150U && cp <= 0x218FU) return true;
  if (cp >= 0x2460U && cp <= 0x24FFU) return true;
  if (cp >= 0xFF10U && cp <= 0xFF19U) return true;
  return false;
}

inline bool cp_is_letter(uint32_t cp) {
  if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
  if (cp < 0x0080U) return false;
  if (cp == 0x00AAU || cp == 0x00B5U || cp == 0x00BAU) return true;
  if (cp >= 0x00C0U && cp <= 0x02C1U && cp != 0x00D7U && cp != 0x00F7U) return true;
  if (cp >= 0x0370U && cp <= 0x052FU) return true;  // Greek, Cyrillic
  if (cp >= 0x0531U && cp <= 0x06FFU && !cp_is_number(cp)) return true;  // Armenian, Hebrew, Arabic
  if (cp >= 0x0900U && cp <= 0x1FFFU) return true;  // Indic, Thai, Georgian, Hangul Jamo, Latin Ext
  if (cp >= 0x3040U && cp <= 0x309FU) return true;  // Hiragana
  if (cp >= 0x30A0U && cp <= 0x30FFU && cp != 0x30A0U && cp != 0x30FBU) return true;  // Katakana
  if (cp >= 0x3100U && cp <= 0x318FU) return true;  // Bopomofo, Hangul Compat
  if (cp >= 0x3400U && cp <= 0x4DBFU) return true;  // CJK Ext A
  if (cp >= 0x4E00U && cp <= 0x9FFFU) return true;  // CJK Unified Ideographs
  if (cp >= 0xAC00U && cp <= 0xD7AFU) return true;  // Hangul Syllables
  if (cp >= 0xF900U && cp <= 0xFAFFU) return true;  // CJK Compat Ideographs
  if ((cp >= 0xFF21U && cp <= 0xFF3AU) || (cp >= 0xFF41U && cp <= 0xFF5AU)) return true;
  if (cp >= 0x20000U && cp <= 0x2FA1FU) return true;  // CJK Ext B-F
  return false;
}

inline uint32_t ascii_lower(uint32_t cp) {
  return (cp >= 'A' && cp <= 'Z') ? (cp + 32U) : cp;
}

// --------------------------------------------------------------------------- //
//  1. Qwen3-VL Byte-Level BPE Tokenizer                                       //
// --------------------------------------------------------------------------- //

class Qwen3VLTokenizer {
 public:
  static constexpr int32_t kPadTokenId = 151643;
  static constexpr int32_t kImStartTokenId = 151644;
  static constexpr int32_t kImEndTokenId = 151645;
  static constexpr int32_t kVisionStartTokenId = 151652;
  static constexpr int32_t kVisionEndTokenId = 151653;
  static constexpr int32_t kImageTokenId = 151655;
  static constexpr int32_t kObjectTokenId = 151669;

  explicit Qwen3VLTokenizer(const std::string& tokenizer_dir) {
    init_byte_to_unicode();
    load_vocab_json(tokenizer_dir + "/vocab.json");
    load_added_tokens_json(tokenizer_dir + "/added_tokens.json");
    load_merges_txt(tokenizer_dir + "/merges.txt");
  }

  std::vector<int32_t> encode(const std::string& text) const {
    std::vector<int32_t> out;
    out.reserve(text.size() / 2 + 16);

    size_t pos = 0;
    size_t seg_start = 0;
    while (pos < text.size()) {
      // Fast check for special/added tokens (all Qwen3-VL special tokens start with '<').
      if (text[pos] == '<') {
        int32_t matched_id = -1;
        size_t matched_len = 0;
        for (const auto& sp : special_tokens_) {
          if (pos + sp.first.size() <= text.size() &&
              std::memcmp(text.data() + pos, sp.first.data(), sp.first.size()) == 0) {
            matched_id = sp.second;
            matched_len = sp.first.size();
            break;
          }
        }
        if (matched_id >= 0) {
          if (pos > seg_start) {
            encode_plain_segment(text.substr(seg_start, pos - seg_start), out);
          }
          // Coalesce runs of identical special tokens (e.g. 1840x <|image_pad|> or 100x <object>).
          out.push_back(matched_id);
          pos += matched_len;
          while (pos + matched_len <= text.size() &&
                 std::memcmp(text.data() + pos, text.data() + pos - matched_len, matched_len) == 0) {
            out.push_back(matched_id);
            pos += matched_len;
          }
          seg_start = pos;
          continue;
        }
      }
      ++pos;
    }
    if (seg_start < text.size()) {
      encode_plain_segment(text.substr(seg_start), out);
    }
    return out;
  }

  static std::string format_referring_prompt(
      const std::string& query,
      int num_image_tokens,
      int num_proposals,
      const std::string& caption = "") {
    std::string user_text;
    if (!caption.empty()) {
      user_text = "Please detect the \"" + query + "\" described in the caption \"" + caption +
                  "\" in the image";
    } else {
      user_text = "Please detect the \"" + query + "\" in the image";
    }
    std::string out;
    out.reserve(static_cast<size_t>(num_image_tokens) * 13 +
                static_cast<size_t>(num_proposals) * 8 + user_text.size() + 128);
    out += "<|im_start|>user\n<|vision_start|>";
    for (int i = 0; i < num_image_tokens; ++i) out += "<|image_pad|>";
    out += "<|vision_end|>";
    out += user_text;
    out += "<|im_end|>\n<|im_start|>assistant\n";
    for (int i = 0; i < num_proposals; ++i) out += "<object>";
    out += "<|im_end|>\n";
    return out;
  }

 private:
  std::array<std::string, 256> byte_to_utf8_;
  std::unordered_map<std::string, int32_t> vocab_;
  std::unordered_map<std::string, int32_t> merge_ranks_;
  std::vector<std::pair<std::string, int32_t>> special_tokens_;

  void init_byte_to_unicode() {
    std::array<bool, 256> direct{};
    for (int b = 33; b <= 126; ++b) direct[static_cast<size_t>(b)] = true;
    for (int b = 161; b <= 172; ++b) direct[static_cast<size_t>(b)] = true;
    for (int b = 174; b <= 255; ++b) direct[static_cast<size_t>(b)] = true;

    uint32_t n = 0;
    for (int b = 0; b < 256; ++b) {
      std::string s;
      if (direct[static_cast<size_t>(b)]) {
        append_utf8(s, static_cast<uint32_t>(b));
      } else {
        append_utf8(s, 256U + n);
        ++n;
      }
      byte_to_utf8_[static_cast<size_t>(b)] = std::move(s);
    }
  }

  void parse_token_id_object(const std::string& json_text, bool record_special) {
    size_t pos = 0;
    while (pos < json_text.size() && json_text[pos] != '{') ++pos;
    if (pos < json_text.size()) ++pos;
    while (pos < json_text.size()) {
      while (pos < json_text.size() &&
             (json_text[pos] == ' ' || json_text[pos] == '\n' || json_text[pos] == '\r' ||
              json_text[pos] == '\t' || json_text[pos] == ',')) {
        ++pos;
      }
      if (pos >= json_text.size() || json_text[pos] == '}') break;
      std::string tok = parse_json_string(json_text, pos);
      while (pos < json_text.size() && json_text[pos] != ':') ++pos;
      if (pos < json_text.size()) ++pos;
      while (pos < json_text.size() &&
             (json_text[pos] == ' ' || json_text[pos] == '\n' || json_text[pos] == '\r' ||
              json_text[pos] == '\t')) {
        ++pos;
      }
      size_t start = pos;
      if (pos < json_text.size() && json_text[pos] == '-') ++pos;
      while (pos < json_text.size() && json_text[pos] >= '0' && json_text[pos] <= '9') ++pos;
      int32_t id = std::stoi(json_text.substr(start, pos - start));
      vocab_[tok] = id;
      if (record_special) {
        special_tokens_.emplace_back(tok, id);
      }
    }
  }

  void load_vocab_json(const std::string& path) {
    std::string txt = read_text_file(path);
    vocab_.reserve(160000);
    parse_token_id_object(txt, false);
  }

  void load_added_tokens_json(const std::string& path) {
    std::string txt = read_text_file(path);
    parse_token_id_object(txt, true);
    std::sort(
        special_tokens_.begin(),
        special_tokens_.end(),
        [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
  }

  void load_merges_txt(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) throw std::runtime_error("Failed to open merges.txt: " + path);
    merge_ranks_.reserve(160000);
    std::string line;
    int32_t rank = 0;
    while (std::getline(ifs, line)) {
      if (!line.empty() && line.back() == '\r') line.pop_back();
      if (line.empty() || line[0] == '#') continue;
      auto sp = line.find(' ');
      if (sp == std::string::npos) continue;
      std::string key;
      key.reserve(line.size());
      key.append(line, 0, sp);
      key.push_back('\0');
      key.append(line, sp + 1, std::string::npos);
      merge_ranks_.emplace(std::move(key), rank++);
    }
  }

  // Pretokenize plain text matching Qwen3-VL regex:
  // (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
  static std::vector<std::string> pretokenize_qwen(const std::string& seg) {
    std::vector<std::string> pieces;
    const auto cps = decode_utf8_spans(seg);
    const size_t n = cps.size();
    size_t i = 0;

    auto emit_span = [&](size_t a, size_t b) {
      size_t byte_begin = cps[a].byte_offset;
      size_t byte_end = cps[b - 1].byte_offset + cps[b - 1].byte_len;
      pieces.push_back(seg.substr(byte_begin, byte_end - byte_begin));
    };

    while (i < n) {
      const uint32_t c0 = cps[i].cp;

      // Branch 1: (?i:'s|'t|'re|'ve|'m|'ll|'d)
      if (c0 == '\'' && i + 1 < n) {
        uint32_t c1 = ascii_lower(cps[i + 1].cp);
        if (i + 2 < n) {
          uint32_t c2 = ascii_lower(cps[i + 2].cp);
          if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
            emit_span(i, i + 3);
            i += 3;
            continue;
          }
        }
        if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
          emit_span(i, i + 2);
          i += 2;
          continue;
        }
      }

      // Branch 2: [^\r\n\p{L}\p{N}]?\p{L}+
      if (cp_is_letter(c0)) {
        size_t j = i + 1;
        while (j < n && cp_is_letter(cps[j].cp)) ++j;
        emit_span(i, j);
        i = j;
        continue;
      }
      if (!cp_is_newline(c0) && !cp_is_letter(c0) && !cp_is_number(c0) && i + 1 < n &&
          cp_is_letter(cps[i + 1].cp)) {
        size_t j = i + 2;
        while (j < n && cp_is_letter(cps[j].cp)) ++j;
        emit_span(i, j);
        i = j;
        continue;
      }

      // Branch 3: \p{N} (single numeric codepoint)
      if (cp_is_number(c0)) {
        emit_span(i, i + 1);
        ++i;
        continue;
      }

      // Branch 4:  ?[^\s\p{L}\p{N}]+[\r\n]*
      {
        size_t p = i;
        if (c0 == ' ' && p + 1 < n && !cp_is_space(cps[p + 1].cp) &&
            !cp_is_letter(cps[p + 1].cp) && !cp_is_number(cps[p + 1].cp)) {
          ++p;
        }
        if (p < n && !cp_is_space(cps[p].cp) && !cp_is_letter(cps[p].cp) &&
            !cp_is_number(cps[p].cp)) {
          size_t j = p + 1;
          while (j < n && !cp_is_space(cps[j].cp) && !cp_is_letter(cps[j].cp) &&
                 !cp_is_number(cps[j].cp)) {
            ++j;
          }
          while (j < n && cp_is_newline(cps[j].cp)) ++j;
          emit_span(i, j);
          i = j;
          continue;
        }
      }

      // Whitespace branches 5, 6, 7: \s*[\r\n]+ | \s+(?!\S) | \s+
      if (cp_is_space(c0)) {
        size_t k = i;
        size_t last_nl = n;
        while (k < n && cp_is_space(cps[k].cp)) {
          if (cp_is_newline(cps[k].cp)) last_nl = k;
          ++k;
        }
        if (last_nl != n) {
          emit_span(i, last_nl + 1);
          i = last_nl + 1;
        } else if (k < n && (k - i) >= 2) {
          emit_span(i, k - 1);
          i = k - 1;
        } else {
          emit_span(i, k);
          i = k;
        }
        continue;
      }

      emit_span(i, i + 1);
      ++i;
    }
    return pieces;
  }

  void bpe_encode_piece(const std::string& piece, std::vector<int32_t>& out) const {
    if (piece.empty()) return;
    std::vector<std::string> syms;
    syms.reserve(piece.size());
    for (unsigned char b : piece) {
      syms.push_back(byte_to_utf8_[b]);
    }

    while (syms.size() > 1) {
      int32_t best_rank = std::numeric_limits<int32_t>::max();
      size_t best_idx = syms.size();
      std::string key;
      for (size_t i = 0; i + 1 < syms.size(); ++i) {
        key.assign(syms[i]);
        key.push_back('\0');
        key.append(syms[i + 1]);
        auto it = merge_ranks_.find(key);
        if (it != merge_ranks_.end() && it->second < best_rank) {
          best_rank = it->second;
          best_idx = i;
        }
      }
      if (best_idx == syms.size()) break;

      const std::string left = syms[best_idx];
      const std::string right = syms[best_idx + 1];
      std::vector<std::string> next;
      next.reserve(syms.size() - 1);
      size_t i = 0;
      while (i < syms.size()) {
        if (i + 1 < syms.size() && syms[i] == left && syms[i + 1] == right) {
          next.push_back(left + right);
          i += 2;
        } else {
          next.push_back(std::move(syms[i]));
          ++i;
        }
      }
      syms = std::move(next);
    }

    for (const auto& s : syms) {
      auto it = vocab_.find(s);
      if (it == vocab_.end()) {
        throw std::runtime_error("BPE symbol missing from Qwen3-VL vocab: " + s);
      }
      out.push_back(it->second);
    }
  }

  void encode_plain_segment(const std::string& seg, std::vector<int32_t>& out) const {
    for (const auto& piece : pretokenize_qwen(seg)) {
      bpe_encode_piece(piece, out);
    }
  }
};

// --------------------------------------------------------------------------- //
//  2. XLM-RoBERTa SentencePiece Unigram Viterbi Tokenizer                     //
// --------------------------------------------------------------------------- //

class XLMRobertaTokenizer {
 public:
  static constexpr int32_t kBosId = 0;  // <s>
  static constexpr int32_t kPadId = 1;  // <pad>
  static constexpr int32_t kEosId = 2;  // </s>
  static constexpr int32_t kUnkId = 3;  // <unk>

  explicit XLMRobertaTokenizer(const std::string& tokenizer_json_or_dir) {
    std::string path = tokenizer_json_or_dir;
    if (path.size() < 5 || path.substr(path.size() - 5) != ".json") {
      path += "/tokenizer.json";
    }
    load_unigram_tokenizer_json(path);
  }

  std::vector<int32_t> encode_single(const std::string& prompt, int max_length = 512) const {
    const std::string norm = normalize_basic_nfkc(prompt);
    const auto cps = decode_utf8_spans(norm);

    // Sequence([WhitespaceSplit, Metaspace('▁', add_prefix_space=True)])
    std::vector<int32_t> ids;
    ids.push_back(kBosId);

    size_t i = 0;
    while (i < cps.size()) {
      while (i < cps.size() && cp_is_space(cps[i].cp)) ++i;
      if (i >= cps.size()) break;
      size_t j = i;
      while (j < cps.size() && !cp_is_space(cps[j].cp)) ++j;

      const size_t b0 = cps[i].byte_offset;
      const size_t b1 = cps[j - 1].byte_offset + cps[j - 1].byte_len;
      std::string meta_word = "\xE2\x96\x81";  // '▁'
      meta_word.append(norm, b0, b1 - b0);
      viterbi_encode_word(meta_word, ids);
      i = j;
    }

    const int max_content = std::max(0, max_length - 2);
    if (static_cast<int>(ids.size()) - 1 > max_content) {
      ids.resize(static_cast<size_t>(1 + max_content));
    }
    ids.push_back(kEosId);
    return ids;
  }

  struct BatchEncoding {
    std::vector<int32_t> input_ids;       // (K, L)
    std::vector<int32_t> attention_mask;  // (K, L)
    int num_prompts = 0;
    int seq_len = 0;
  };

  BatchEncoding encode_batch(
      const std::vector<std::string>& prompts, int fixed_length = 0, int max_length = 512) const {
    std::vector<std::vector<int32_t>> rows;
    rows.reserve(prompts.size());
    int target_len = fixed_length;
    for (const auto& p : prompts) {
      auto r = encode_single(p, fixed_length > 0 ? std::min(fixed_length, max_length) : max_length);
      if (fixed_length <= 0) target_len = std::max(target_len, static_cast<int>(r.size()));
      rows.push_back(std::move(r));
    }
    if (target_len <= 0) target_len = 2;

    BatchEncoding out;
    out.num_prompts = static_cast<int>(prompts.size());
    out.seq_len = target_len;
    out.input_ids.assign(static_cast<size_t>(out.num_prompts) * static_cast<size_t>(target_len), kPadId);
    out.attention_mask.assign(static_cast<size_t>(out.num_prompts) * static_cast<size_t>(target_len), 0);

    for (int r = 0; r < out.num_prompts; ++r) {
      const auto& ids = rows[static_cast<size_t>(r)];
      const int copy_n = std::min(target_len, static_cast<int>(ids.size()));
      for (int c = 0; c < copy_n; ++c) {
        const size_t idx =
            static_cast<size_t>(r) * static_cast<size_t>(target_len) + static_cast<size_t>(c);
        out.input_ids[idx] = ids[static_cast<size_t>(c)];
        out.attention_mask[idx] = 1;
      }
    }
    return out;
  }

 private:
  struct TrieNode {
    std::vector<std::pair<uint8_t, int32_t>> edges;
    int32_t token_id = -1;
    double score = -1e100;
  };

  std::vector<TrieNode> trie_;
  double min_score_ = 0.0;

  int32_t find_child(int32_t node, uint8_t ch) const {
    const auto& edges = trie_[static_cast<size_t>(node)].edges;
    for (const auto& kv : edges) {
      if (kv.first == ch) return kv.second;
    }
    return -1;
  }

  void insert_piece(const std::string& piece, int32_t id, double score) {
    int32_t cur = 0;
    for (unsigned char ch : piece) {
      int32_t nxt = find_child(cur, ch);
      if (nxt < 0) {
        nxt = static_cast<int32_t>(trie_.size());
        trie_.emplace_back();
        trie_[static_cast<size_t>(cur)].edges.emplace_back(ch, nxt);
      }
      cur = nxt;
    }
    trie_[static_cast<size_t>(cur)].token_id = id;
    trie_[static_cast<size_t>(cur)].score = score;
  }

  void load_unigram_tokenizer_json(const std::string& path) {
    std::string txt = read_text_file(path);
    // Locate `"model"` -> `"vocab": [`
    auto mpos = txt.find("\"model\"");
    if (mpos == std::string::npos) throw std::runtime_error("Missing \"model\" in " + path);
    auto vpos = txt.find("\"vocab\"", mpos);
    if (vpos == std::string::npos) throw std::runtime_error("Missing \"vocab\" in " + path);
    size_t pos = txt.find('[', vpos);
    if (pos == std::string::npos) throw std::runtime_error("Expected '[' for Unigram vocab");
    ++pos;

    trie_.clear();
    trie_.reserve(600000);
    trie_.emplace_back();

    int32_t tok_id = 0;
    min_score_ = 0.0;
    while (pos < txt.size()) {
      while (pos < txt.size() &&
             (txt[pos] == ' ' || txt[pos] == '\n' || txt[pos] == '\r' || txt[pos] == '\t' ||
              txt[pos] == ',')) {
        ++pos;
      }
      if (pos >= txt.size() || txt[pos] == ']') break;
      if (txt[pos] != '[') {
        throw std::runtime_error("Unigram vocab: expected '[' at pos " + std::to_string(pos));
      }
      ++pos;
      std::string piece = parse_json_string(txt, pos);
      while (pos < txt.size() &&
             (txt[pos] == ' ' || txt[pos] == '\n' || txt[pos] == '\r' || txt[pos] == '\t' ||
              txt[pos] == ',')) {
        ++pos;
      }
      size_t s0 = pos;
      while (pos < txt.size() && txt[pos] != ']' && txt[pos] != ' ' && txt[pos] != '\n' &&
             txt[pos] != '\r') {
        ++pos;
      }
      double score = std::stod(txt.substr(s0, pos - s0));
      while (pos < txt.size() && txt[pos] != ']') ++pos;
      if (pos < txt.size()) ++pos;

      // Skip special control tokens 0..3 from Trie matching so plain text uses subword pieces.
      if (tok_id >= 4 && !piece.empty()) {
        insert_piece(piece, tok_id, score);
        min_score_ = std::min(min_score_, score);
      }
      ++tok_id;
    }
  }

  static std::string normalize_basic_nfkc(const std::string& s) {
    const auto cps = decode_utf8_spans(s);
    std::string out;
    out.reserve(s.size());
    for (const auto& c : cps) {
      if (c.cp == 0x3000U) {
        out.push_back(' ');
      } else if (c.cp >= 0xFF01U && c.cp <= 0xFF5EU) {
        append_utf8(out, c.cp - 0xFEE0U);
      } else {
        out.append(s, c.byte_offset, c.byte_len);
      }
    }
    return out;
  }

  void viterbi_encode_word(const std::string& word, std::vector<int32_t>& out) const {
    const size_t len = word.size();
    if (len == 0) return;

    const auto cps = decode_utf8_spans(word);
    std::vector<uint8_t> is_boundary(len + 1, 0);
    std::vector<size_t> next_cp_end(len, 0);
    for (const auto& c : cps) {
      is_boundary[c.byte_offset] = 1;
      next_cp_end[c.byte_offset] = c.byte_offset + c.byte_len;
    }
    is_boundary[len] = 1;

    std::vector<double> best_score(len + 1, -1e100);
    std::vector<int32_t> best_id(len + 1, kUnkId);
    std::vector<size_t> best_prev(len + 1, 0);
    best_score[0] = 0.0;

    for (size_t pos = 0; pos < len; ++pos) {
      if (!is_boundary[pos] || best_score[pos] <= -1e90) continue;
      int32_t node = 0;
      bool matched_any = false;
      for (size_t end = pos; end < len; ++end) {
        node = find_child(node, static_cast<uint8_t>(word[end]));
        if (node < 0) break;
        const auto& tn = trie_[static_cast<size_t>(node)];
        if (tn.token_id >= 0 && is_boundary[end + 1]) {
          matched_any = true;
          double cand = best_score[pos] + tn.score;
          if (cand > best_score[end + 1]) {
            best_score[end + 1] = cand;
            best_id[end + 1] = tn.token_id;
            best_prev[end + 1] = pos;
          }
        }
      }
      if (!matched_any) {
        size_t nxt = next_cp_end[pos];
        double cand = best_score[pos] + (min_score_ - 10.0);
        if (cand > best_score[nxt]) {
          best_score[nxt] = cand;
          best_id[nxt] = kUnkId;
          best_prev[nxt] = pos;
        }
      }
    }

    // Backtrack from len -> 0, coalescing consecutive <unk> tokens as SentencePiece fuse_unk does.
    std::vector<int32_t> rev;
    size_t cur = len;
    while (cur > 0) {
      int32_t tid = best_id[cur];
      if (tid == kUnkId && !rev.empty() && rev.back() == kUnkId) {
        cur = best_prev[cur];
        continue;
      }
      rev.push_back(tid);
      cur = best_prev[cur];
    }
    for (auto it = rev.rbegin(); it != rev.rend(); ++it) {
      out.push_back(*it);
    }
  }
};

}  // namespace wedetect_cpp
