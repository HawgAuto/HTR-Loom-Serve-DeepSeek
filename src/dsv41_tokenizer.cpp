#include "dsv41_tokenizer.hpp"

#include <algorithm>
#if defined(__AVX2__)
#include <immintrin.h>
#endif
#include <atomic>
#include <cctype>
#include <random>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <sstream>

namespace dsv41 {
namespace {
struct CpRange { uint32_t lo; uint32_t hi; };
template <size_t N>
inline bool in_ranges(uint32_t cp, const CpRange (&tbl)[N]) {
  size_t lo = 0, hi = N;
  while (lo < hi) {
    size_t mid = (lo + hi) >> 1;
    if (cp < tbl[mid].lo) hi = mid;
    else if (cp > tbl[mid].hi) lo = mid + 1;
    else return true;
  }
  return false;
}
static constexpr CpRange kUniL[] = {
  {0x41, 0x5A}, {0x61, 0x7A}, {0xAA, 0xAA}, {0xB5, 0xB5}, {0xBA, 0xBA}, {0xC0, 0xD6},
  {0xD8, 0xF6}, {0xF8, 0x2C1}, {0x2C6, 0x2D1}, {0x2E0, 0x2E4}, {0x2EC, 0x2EC}, {0x2EE, 0x2EE},
  {0x370, 0x374}, {0x376, 0x377}, {0x37A, 0x37D}, {0x37F, 0x37F}, {0x386, 0x386}, {0x388, 0x38A},
  {0x38C, 0x38C}, {0x38E, 0x3A1}, {0x3A3, 0x3F5}, {0x3F7, 0x481}, {0x48A, 0x52F}, {0x531, 0x556},
  {0x559, 0x559}, {0x560, 0x588}, {0x5D0, 0x5EA}, {0x5EF, 0x5F2}, {0x620, 0x64A}, {0x66E, 0x66F},
  {0x671, 0x6D3}, {0x6D5, 0x6D5}, {0x6E5, 0x6E6}, {0x6EE, 0x6EF}, {0x6FA, 0x6FC}, {0x6FF, 0x6FF},
  {0x710, 0x710}, {0x712, 0x72F}, {0x74D, 0x7A5}, {0x7B1, 0x7B1}, {0x7CA, 0x7EA}, {0x7F4, 0x7F5},
  {0x7FA, 0x7FA}, {0x800, 0x815}, {0x81A, 0x81A}, {0x824, 0x824}, {0x828, 0x828}, {0x840, 0x858},
  {0x860, 0x86A}, {0x870, 0x887}, {0x889, 0x88E}, {0x8A0, 0x8C9}, {0x904, 0x939}, {0x93D, 0x93D},
  {0x950, 0x950}, {0x958, 0x961}, {0x971, 0x980}, {0x985, 0x98C}, {0x98F, 0x990}, {0x993, 0x9A8},
  {0x9AA, 0x9B0}, {0x9B2, 0x9B2}, {0x9B6, 0x9B9}, {0x9BD, 0x9BD}, {0x9CE, 0x9CE}, {0x9DC, 0x9DD},
  {0x9DF, 0x9E1}, {0x9F0, 0x9F1}, {0x9FC, 0x9FC}, {0xA05, 0xA0A}, {0xA0F, 0xA10}, {0xA13, 0xA28},
  {0xA2A, 0xA30}, {0xA32, 0xA33}, {0xA35, 0xA36}, {0xA38, 0xA39}, {0xA59, 0xA5C}, {0xA5E, 0xA5E},
  {0xA72, 0xA74}, {0xA85, 0xA8D}, {0xA8F, 0xA91}, {0xA93, 0xAA8}, {0xAAA, 0xAB0}, {0xAB2, 0xAB3},
  {0xAB5, 0xAB9}, {0xABD, 0xABD}, {0xAD0, 0xAD0}, {0xAE0, 0xAE1}, {0xAF9, 0xAF9}, {0xB05, 0xB0C},
  {0xB0F, 0xB10}, {0xB13, 0xB28}, {0xB2A, 0xB30}, {0xB32, 0xB33}, {0xB35, 0xB39}, {0xB3D, 0xB3D},
  {0xB5C, 0xB5D}, {0xB5F, 0xB61}, {0xB71, 0xB71}, {0xB83, 0xB83}, {0xB85, 0xB8A}, {0xB8E, 0xB90},
  {0xB92, 0xB95}, {0xB99, 0xB9A}, {0xB9C, 0xB9C}, {0xB9E, 0xB9F}, {0xBA3, 0xBA4}, {0xBA8, 0xBAA},
  {0xBAE, 0xBB9}, {0xBD0, 0xBD0}, {0xC05, 0xC0C}, {0xC0E, 0xC10}, {0xC12, 0xC28}, {0xC2A, 0xC39},
  {0xC3D, 0xC3D}, {0xC58, 0xC5A}, {0xC5D, 0xC5D}, {0xC60, 0xC61}, {0xC80, 0xC80}, {0xC85, 0xC8C},
  {0xC8E, 0xC90}, {0xC92, 0xCA8}, {0xCAA, 0xCB3}, {0xCB5, 0xCB9}, {0xCBD, 0xCBD}, {0xCDD, 0xCDE},
  {0xCE0, 0xCE1}, {0xCF1, 0xCF2}, {0xD04, 0xD0C}, {0xD0E, 0xD10}, {0xD12, 0xD3A}, {0xD3D, 0xD3D},
  {0xD4E, 0xD4E}, {0xD54, 0xD56}, {0xD5F, 0xD61}, {0xD7A, 0xD7F}, {0xD85, 0xD96}, {0xD9A, 0xDB1},
  {0xDB3, 0xDBB}, {0xDBD, 0xDBD}, {0xDC0, 0xDC6}, {0xE01, 0xE30}, {0xE32, 0xE33}, {0xE40, 0xE46},
  {0xE81, 0xE82}, {0xE84, 0xE84}, {0xE86, 0xE8A}, {0xE8C, 0xEA3}, {0xEA5, 0xEA5}, {0xEA7, 0xEB0},
  {0xEB2, 0xEB3}, {0xEBD, 0xEBD}, {0xEC0, 0xEC4}, {0xEC6, 0xEC6}, {0xEDC, 0xEDF}, {0xF00, 0xF00},
  {0xF40, 0xF47}, {0xF49, 0xF6C}, {0xF88, 0xF8C}, {0x1000, 0x102A}, {0x103F, 0x103F}, {0x1050, 0x1055},
  {0x105A, 0x105D}, {0x1061, 0x1061}, {0x1065, 0x1066}, {0x106E, 0x1070}, {0x1075, 0x1081}, {0x108E, 0x108E},
  {0x10A0, 0x10C5}, {0x10C7, 0x10C7}, {0x10CD, 0x10CD}, {0x10D0, 0x10FA}, {0x10FC, 0x1248}, {0x124A, 0x124D},
  {0x1250, 0x1256}, {0x1258, 0x1258}, {0x125A, 0x125D}, {0x1260, 0x1288}, {0x128A, 0x128D}, {0x1290, 0x12B0},
  {0x12B2, 0x12B5}, {0x12B8, 0x12BE}, {0x12C0, 0x12C0}, {0x12C2, 0x12C5}, {0x12C8, 0x12D6}, {0x12D8, 0x1310},
  {0x1312, 0x1315}, {0x1318, 0x135A}, {0x1380, 0x138F}, {0x13A0, 0x13F5}, {0x13F8, 0x13FD}, {0x1401, 0x166C},
  {0x166F, 0x167F}, {0x1681, 0x169A}, {0x16A0, 0x16EA}, {0x16F1, 0x16F8}, {0x1700, 0x1711}, {0x171F, 0x1731},
  {0x1740, 0x1751}, {0x1760, 0x176C}, {0x176E, 0x1770}, {0x1780, 0x17B3}, {0x17D7, 0x17D7}, {0x17DC, 0x17DC},
  {0x1820, 0x1878}, {0x1880, 0x1884}, {0x1887, 0x18A8}, {0x18AA, 0x18AA}, {0x18B0, 0x18F5}, {0x1900, 0x191E},
  {0x1950, 0x196D}, {0x1970, 0x1974}, {0x1980, 0x19AB}, {0x19B0, 0x19C9}, {0x1A00, 0x1A16}, {0x1A20, 0x1A54},
  {0x1AA7, 0x1AA7}, {0x1B05, 0x1B33}, {0x1B45, 0x1B4C}, {0x1B83, 0x1BA0}, {0x1BAE, 0x1BAF}, {0x1BBA, 0x1BE5},
  {0x1C00, 0x1C23}, {0x1C4D, 0x1C4F}, {0x1C5A, 0x1C7D}, {0x1C80, 0x1C88}, {0x1C90, 0x1CBA}, {0x1CBD, 0x1CBF},
  {0x1CE9, 0x1CEC}, {0x1CEE, 0x1CF3}, {0x1CF5, 0x1CF6}, {0x1CFA, 0x1CFA}, {0x1D00, 0x1DBF}, {0x1E00, 0x1F15},
  {0x1F18, 0x1F1D}, {0x1F20, 0x1F45}, {0x1F48, 0x1F4D}, {0x1F50, 0x1F57}, {0x1F59, 0x1F59}, {0x1F5B, 0x1F5B},
  {0x1F5D, 0x1F5D}, {0x1F5F, 0x1F7D}, {0x1F80, 0x1FB4}, {0x1FB6, 0x1FBC}, {0x1FBE, 0x1FBE}, {0x1FC2, 0x1FC4},
  {0x1FC6, 0x1FCC}, {0x1FD0, 0x1FD3}, {0x1FD6, 0x1FDB}, {0x1FE0, 0x1FEC}, {0x1FF2, 0x1FF4}, {0x1FF6, 0x1FFC},
  {0x2071, 0x2071}, {0x207F, 0x207F}, {0x2090, 0x209C}, {0x2102, 0x2102}, {0x2107, 0x2107}, {0x210A, 0x2113},
  {0x2115, 0x2115}, {0x2119, 0x211D}, {0x2124, 0x2124}, {0x2126, 0x2126}, {0x2128, 0x2128}, {0x212A, 0x212D},
  {0x212F, 0x2139}, {0x213C, 0x213F}, {0x2145, 0x2149}, {0x214E, 0x214E}, {0x2183, 0x2184}, {0x2C00, 0x2CE4},
  {0x2CEB, 0x2CEE}, {0x2CF2, 0x2CF3}, {0x2D00, 0x2D25}, {0x2D27, 0x2D27}, {0x2D2D, 0x2D2D}, {0x2D30, 0x2D67},
  {0x2D6F, 0x2D6F}, {0x2D80, 0x2D96}, {0x2DA0, 0x2DA6}, {0x2DA8, 0x2DAE}, {0x2DB0, 0x2DB6}, {0x2DB8, 0x2DBE},
  {0x2DC0, 0x2DC6}, {0x2DC8, 0x2DCE}, {0x2DD0, 0x2DD6}, {0x2DD8, 0x2DDE}, {0x2E2F, 0x2E2F}, {0x3005, 0x3006},
  {0x3031, 0x3035}, {0x303B, 0x303C}, {0x3041, 0x3096}, {0x309D, 0x309F}, {0x30A1, 0x30FA}, {0x30FC, 0x30FF},
  {0x3105, 0x312F}, {0x3131, 0x318E}, {0x31A0, 0x31BF}, {0x31F0, 0x31FF}, {0x3400, 0x4DBF}, {0x4E00, 0xA48C},
  {0xA4D0, 0xA4FD}, {0xA500, 0xA60C}, {0xA610, 0xA61F}, {0xA62A, 0xA62B}, {0xA640, 0xA66E}, {0xA67F, 0xA69D},
  {0xA6A0, 0xA6E5}, {0xA717, 0xA71F}, {0xA722, 0xA788}, {0xA78B, 0xA7CA}, {0xA7D0, 0xA7D1}, {0xA7D3, 0xA7D3},
  {0xA7D5, 0xA7D9}, {0xA7F2, 0xA801}, {0xA803, 0xA805}, {0xA807, 0xA80A}, {0xA80C, 0xA822}, {0xA840, 0xA873},
  {0xA882, 0xA8B3}, {0xA8F2, 0xA8F7}, {0xA8FB, 0xA8FB}, {0xA8FD, 0xA8FE}, {0xA90A, 0xA925}, {0xA930, 0xA946},
  {0xA960, 0xA97C}, {0xA984, 0xA9B2}, {0xA9CF, 0xA9CF}, {0xA9E0, 0xA9E4}, {0xA9E6, 0xA9EF}, {0xA9FA, 0xA9FE},
  {0xAA00, 0xAA28}, {0xAA40, 0xAA42}, {0xAA44, 0xAA4B}, {0xAA60, 0xAA76}, {0xAA7A, 0xAA7A}, {0xAA7E, 0xAAAF},
  {0xAAB1, 0xAAB1}, {0xAAB5, 0xAAB6}, {0xAAB9, 0xAABD}, {0xAAC0, 0xAAC0}, {0xAAC2, 0xAAC2}, {0xAADB, 0xAADD},
  {0xAAE0, 0xAAEA}, {0xAAF2, 0xAAF4}, {0xAB01, 0xAB06}, {0xAB09, 0xAB0E}, {0xAB11, 0xAB16}, {0xAB20, 0xAB26},
  {0xAB28, 0xAB2E}, {0xAB30, 0xAB5A}, {0xAB5C, 0xAB69}, {0xAB70, 0xABE2}, {0xAC00, 0xD7A3}, {0xD7B0, 0xD7C6},
  {0xD7CB, 0xD7FB}, {0xF900, 0xFA6D}, {0xFA70, 0xFAD9}, {0xFB00, 0xFB06}, {0xFB13, 0xFB17}, {0xFB1D, 0xFB1D},
  {0xFB1F, 0xFB28}, {0xFB2A, 0xFB36}, {0xFB38, 0xFB3C}, {0xFB3E, 0xFB3E}, {0xFB40, 0xFB41}, {0xFB43, 0xFB44},
  {0xFB46, 0xFBB1}, {0xFBD3, 0xFD3D}, {0xFD50, 0xFD8F}, {0xFD92, 0xFDC7}, {0xFDF0, 0xFDFB}, {0xFE70, 0xFE74},
  {0xFE76, 0xFEFC}, {0xFF21, 0xFF3A}, {0xFF41, 0xFF5A}, {0xFF66, 0xFFBE}, {0xFFC2, 0xFFC7}, {0xFFCA, 0xFFCF},
  {0xFFD2, 0xFFD7}, {0xFFDA, 0xFFDC}, {0x10000, 0x1000B}, {0x1000D, 0x10026}, {0x10028, 0x1003A}, {0x1003C, 0x1003D},
  {0x1003F, 0x1004D}, {0x10050, 0x1005D}, {0x10080, 0x100FA}, {0x10280, 0x1029C}, {0x102A0, 0x102D0}, {0x10300, 0x1031F},
  {0x1032D, 0x10340}, {0x10342, 0x10349}, {0x10350, 0x10375}, {0x10380, 0x1039D}, {0x103A0, 0x103C3}, {0x103C8, 0x103CF},
  {0x10400, 0x1049D}, {0x104B0, 0x104D3}, {0x104D8, 0x104FB}, {0x10500, 0x10527}, {0x10530, 0x10563}, {0x10570, 0x1057A},
  {0x1057C, 0x1058A}, {0x1058C, 0x10592}, {0x10594, 0x10595}, {0x10597, 0x105A1}, {0x105A3, 0x105B1}, {0x105B3, 0x105B9},
  {0x105BB, 0x105BC}, {0x10600, 0x10736}, {0x10740, 0x10755}, {0x10760, 0x10767}, {0x10780, 0x10785}, {0x10787, 0x107B0},
  {0x107B2, 0x107BA}, {0x10800, 0x10805}, {0x10808, 0x10808}, {0x1080A, 0x10835}, {0x10837, 0x10838}, {0x1083C, 0x1083C},
  {0x1083F, 0x10855}, {0x10860, 0x10876}, {0x10880, 0x1089E}, {0x108E0, 0x108F2}, {0x108F4, 0x108F5}, {0x10900, 0x10915},
  {0x10920, 0x10939}, {0x10980, 0x109B7}, {0x109BE, 0x109BF}, {0x10A00, 0x10A00}, {0x10A10, 0x10A13}, {0x10A15, 0x10A17},
  {0x10A19, 0x10A35}, {0x10A60, 0x10A7C}, {0x10A80, 0x10A9C}, {0x10AC0, 0x10AC7}, {0x10AC9, 0x10AE4}, {0x10B00, 0x10B35},
  {0x10B40, 0x10B55}, {0x10B60, 0x10B72}, {0x10B80, 0x10B91}, {0x10C00, 0x10C48}, {0x10C80, 0x10CB2}, {0x10CC0, 0x10CF2},
  {0x10D00, 0x10D23}, {0x10E80, 0x10EA9}, {0x10EB0, 0x10EB1}, {0x10F00, 0x10F1C}, {0x10F27, 0x10F27}, {0x10F30, 0x10F45},
  {0x10F70, 0x10F81}, {0x10FB0, 0x10FC4}, {0x10FE0, 0x10FF6}, {0x11003, 0x11037}, {0x11071, 0x11072}, {0x11075, 0x11075},
  {0x11083, 0x110AF}, {0x110D0, 0x110E8}, {0x11103, 0x11126}, {0x11144, 0x11144}, {0x11147, 0x11147}, {0x11150, 0x11172},
  {0x11176, 0x11176}, {0x11183, 0x111B2}, {0x111C1, 0x111C4}, {0x111DA, 0x111DA}, {0x111DC, 0x111DC}, {0x11200, 0x11211},
  {0x11213, 0x1122B}, {0x1123F, 0x11240}, {0x11280, 0x11286}, {0x11288, 0x11288}, {0x1128A, 0x1128D}, {0x1128F, 0x1129D},
  {0x1129F, 0x112A8}, {0x112B0, 0x112DE}, {0x11305, 0x1130C}, {0x1130F, 0x11310}, {0x11313, 0x11328}, {0x1132A, 0x11330},
  {0x11332, 0x11333}, {0x11335, 0x11339}, {0x1133D, 0x1133D}, {0x11350, 0x11350}, {0x1135D, 0x11361}, {0x11400, 0x11434},
  {0x11447, 0x1144A}, {0x1145F, 0x11461}, {0x11480, 0x114AF}, {0x114C4, 0x114C5}, {0x114C7, 0x114C7}, {0x11580, 0x115AE},
  {0x115D8, 0x115DB}, {0x11600, 0x1162F}, {0x11644, 0x11644}, {0x11680, 0x116AA}, {0x116B8, 0x116B8}, {0x11700, 0x1171A},
  {0x11740, 0x11746}, {0x11800, 0x1182B}, {0x118A0, 0x118DF}, {0x118FF, 0x11906}, {0x11909, 0x11909}, {0x1190C, 0x11913},
  {0x11915, 0x11916}, {0x11918, 0x1192F}, {0x1193F, 0x1193F}, {0x11941, 0x11941}, {0x119A0, 0x119A7}, {0x119AA, 0x119D0},
  {0x119E1, 0x119E1}, {0x119E3, 0x119E3}, {0x11A00, 0x11A00}, {0x11A0B, 0x11A32}, {0x11A3A, 0x11A3A}, {0x11A50, 0x11A50},
  {0x11A5C, 0x11A89}, {0x11A9D, 0x11A9D}, {0x11AB0, 0x11AF8}, {0x11C00, 0x11C08}, {0x11C0A, 0x11C2E}, {0x11C40, 0x11C40},
  {0x11C72, 0x11C8F}, {0x11D00, 0x11D06}, {0x11D08, 0x11D09}, {0x11D0B, 0x11D30}, {0x11D46, 0x11D46}, {0x11D60, 0x11D65},
  {0x11D67, 0x11D68}, {0x11D6A, 0x11D89}, {0x11D98, 0x11D98}, {0x11EE0, 0x11EF2}, {0x11F02, 0x11F02}, {0x11F04, 0x11F10},
  {0x11F12, 0x11F33}, {0x11FB0, 0x11FB0}, {0x12000, 0x12399}, {0x12480, 0x12543}, {0x12F90, 0x12FF0}, {0x13000, 0x1342F},
  {0x13441, 0x13446}, {0x14400, 0x14646}, {0x16800, 0x16A38}, {0x16A40, 0x16A5E}, {0x16A70, 0x16ABE}, {0x16AD0, 0x16AED},
  {0x16B00, 0x16B2F}, {0x16B40, 0x16B43}, {0x16B63, 0x16B77}, {0x16B7D, 0x16B8F}, {0x16E40, 0x16E7F}, {0x16F00, 0x16F4A},
  {0x16F50, 0x16F50}, {0x16F93, 0x16F9F}, {0x16FE0, 0x16FE1}, {0x16FE3, 0x16FE3}, {0x17000, 0x187F7}, {0x18800, 0x18CD5},
  {0x18D00, 0x18D08}, {0x1AFF0, 0x1AFF3}, {0x1AFF5, 0x1AFFB}, {0x1AFFD, 0x1AFFE}, {0x1B000, 0x1B122}, {0x1B132, 0x1B132},
  {0x1B150, 0x1B152}, {0x1B155, 0x1B155}, {0x1B164, 0x1B167}, {0x1B170, 0x1B2FB}, {0x1BC00, 0x1BC6A}, {0x1BC70, 0x1BC7C},
  {0x1BC80, 0x1BC88}, {0x1BC90, 0x1BC99}, {0x1D400, 0x1D454}, {0x1D456, 0x1D49C}, {0x1D49E, 0x1D49F}, {0x1D4A2, 0x1D4A2},
  {0x1D4A5, 0x1D4A6}, {0x1D4A9, 0x1D4AC}, {0x1D4AE, 0x1D4B9}, {0x1D4BB, 0x1D4BB}, {0x1D4BD, 0x1D4C3}, {0x1D4C5, 0x1D505},
  {0x1D507, 0x1D50A}, {0x1D50D, 0x1D514}, {0x1D516, 0x1D51C}, {0x1D51E, 0x1D539}, {0x1D53B, 0x1D53E}, {0x1D540, 0x1D544},
  {0x1D546, 0x1D546}, {0x1D54A, 0x1D550}, {0x1D552, 0x1D6A5}, {0x1D6A8, 0x1D6C0}, {0x1D6C2, 0x1D6DA}, {0x1D6DC, 0x1D6FA},
  {0x1D6FC, 0x1D714}, {0x1D716, 0x1D734}, {0x1D736, 0x1D74E}, {0x1D750, 0x1D76E}, {0x1D770, 0x1D788}, {0x1D78A, 0x1D7A8},
  {0x1D7AA, 0x1D7C2}, {0x1D7C4, 0x1D7CB}, {0x1DF00, 0x1DF1E}, {0x1DF25, 0x1DF2A}, {0x1E030, 0x1E06D}, {0x1E100, 0x1E12C},
  {0x1E137, 0x1E13D}, {0x1E14E, 0x1E14E}, {0x1E290, 0x1E2AD}, {0x1E2C0, 0x1E2EB}, {0x1E4D0, 0x1E4EB}, {0x1E7E0, 0x1E7E6},
  {0x1E7E8, 0x1E7EB}, {0x1E7ED, 0x1E7EE}, {0x1E7F0, 0x1E7FE}, {0x1E800, 0x1E8C4}, {0x1E900, 0x1E943}, {0x1E94B, 0x1E94B},
  {0x1EE00, 0x1EE03}, {0x1EE05, 0x1EE1F}, {0x1EE21, 0x1EE22}, {0x1EE24, 0x1EE24}, {0x1EE27, 0x1EE27}, {0x1EE29, 0x1EE32},
  {0x1EE34, 0x1EE37}, {0x1EE39, 0x1EE39}, {0x1EE3B, 0x1EE3B}, {0x1EE42, 0x1EE42}, {0x1EE47, 0x1EE47}, {0x1EE49, 0x1EE49},
  {0x1EE4B, 0x1EE4B}, {0x1EE4D, 0x1EE4F}, {0x1EE51, 0x1EE52}, {0x1EE54, 0x1EE54}, {0x1EE57, 0x1EE57}, {0x1EE59, 0x1EE59},
  {0x1EE5B, 0x1EE5B}, {0x1EE5D, 0x1EE5D}, {0x1EE5F, 0x1EE5F}, {0x1EE61, 0x1EE62}, {0x1EE64, 0x1EE64}, {0x1EE67, 0x1EE6A},
  {0x1EE6C, 0x1EE72}, {0x1EE74, 0x1EE77}, {0x1EE79, 0x1EE7C}, {0x1EE7E, 0x1EE7E}, {0x1EE80, 0x1EE89}, {0x1EE8B, 0x1EE9B},
  {0x1EEA1, 0x1EEA3}, {0x1EEA5, 0x1EEA9}, {0x1EEAB, 0x1EEBB}, {0x20000, 0x2A6DF}, {0x2A700, 0x2B739}, {0x2B740, 0x2B81D},
  {0x2B820, 0x2CEA1}, {0x2CEB0, 0x2EBE0}, {0x2F800, 0x2FA1D}, {0x30000, 0x3134A}, {0x31350, 0x323AF},
};
static constexpr CpRange kUniM[] = {
  {0x300, 0x36F}, {0x483, 0x489}, {0x591, 0x5BD}, {0x5BF, 0x5BF}, {0x5C1, 0x5C2}, {0x5C4, 0x5C5},
  {0x5C7, 0x5C7}, {0x610, 0x61A}, {0x64B, 0x65F}, {0x670, 0x670}, {0x6D6, 0x6DC}, {0x6DF, 0x6E4},
  {0x6E7, 0x6E8}, {0x6EA, 0x6ED}, {0x711, 0x711}, {0x730, 0x74A}, {0x7A6, 0x7B0}, {0x7EB, 0x7F3},
  {0x7FD, 0x7FD}, {0x816, 0x819}, {0x81B, 0x823}, {0x825, 0x827}, {0x829, 0x82D}, {0x859, 0x85B},
  {0x898, 0x89F}, {0x8CA, 0x8E1}, {0x8E3, 0x903}, {0x93A, 0x93C}, {0x93E, 0x94F}, {0x951, 0x957},
  {0x962, 0x963}, {0x981, 0x983}, {0x9BC, 0x9BC}, {0x9BE, 0x9C4}, {0x9C7, 0x9C8}, {0x9CB, 0x9CD},
  {0x9D7, 0x9D7}, {0x9E2, 0x9E3}, {0x9FE, 0x9FE}, {0xA01, 0xA03}, {0xA3C, 0xA3C}, {0xA3E, 0xA42},
  {0xA47, 0xA48}, {0xA4B, 0xA4D}, {0xA51, 0xA51}, {0xA70, 0xA71}, {0xA75, 0xA75}, {0xA81, 0xA83},
  {0xABC, 0xABC}, {0xABE, 0xAC5}, {0xAC7, 0xAC9}, {0xACB, 0xACD}, {0xAE2, 0xAE3}, {0xAFA, 0xAFF},
  {0xB01, 0xB03}, {0xB3C, 0xB3C}, {0xB3E, 0xB44}, {0xB47, 0xB48}, {0xB4B, 0xB4D}, {0xB55, 0xB57},
  {0xB62, 0xB63}, {0xB82, 0xB82}, {0xBBE, 0xBC2}, {0xBC6, 0xBC8}, {0xBCA, 0xBCD}, {0xBD7, 0xBD7},
  {0xC00, 0xC04}, {0xC3C, 0xC3C}, {0xC3E, 0xC44}, {0xC46, 0xC48}, {0xC4A, 0xC4D}, {0xC55, 0xC56},
  {0xC62, 0xC63}, {0xC81, 0xC83}, {0xCBC, 0xCBC}, {0xCBE, 0xCC4}, {0xCC6, 0xCC8}, {0xCCA, 0xCCD},
  {0xCD5, 0xCD6}, {0xCE2, 0xCE3}, {0xCF3, 0xCF3}, {0xD00, 0xD03}, {0xD3B, 0xD3C}, {0xD3E, 0xD44},
  {0xD46, 0xD48}, {0xD4A, 0xD4D}, {0xD57, 0xD57}, {0xD62, 0xD63}, {0xD81, 0xD83}, {0xDCA, 0xDCA},
  {0xDCF, 0xDD4}, {0xDD6, 0xDD6}, {0xDD8, 0xDDF}, {0xDF2, 0xDF3}, {0xE31, 0xE31}, {0xE34, 0xE3A},
  {0xE47, 0xE4E}, {0xEB1, 0xEB1}, {0xEB4, 0xEBC}, {0xEC8, 0xECE}, {0xF18, 0xF19}, {0xF35, 0xF35},
  {0xF37, 0xF37}, {0xF39, 0xF39}, {0xF3E, 0xF3F}, {0xF71, 0xF84}, {0xF86, 0xF87}, {0xF8D, 0xF97},
  {0xF99, 0xFBC}, {0xFC6, 0xFC6}, {0x102B, 0x103E}, {0x1056, 0x1059}, {0x105E, 0x1060}, {0x1062, 0x1064},
  {0x1067, 0x106D}, {0x1071, 0x1074}, {0x1082, 0x108D}, {0x108F, 0x108F}, {0x109A, 0x109D}, {0x135D, 0x135F},
  {0x1712, 0x1715}, {0x1732, 0x1734}, {0x1752, 0x1753}, {0x1772, 0x1773}, {0x17B4, 0x17D3}, {0x17DD, 0x17DD},
  {0x180B, 0x180D}, {0x180F, 0x180F}, {0x1885, 0x1886}, {0x18A9, 0x18A9}, {0x1920, 0x192B}, {0x1930, 0x193B},
  {0x1A17, 0x1A1B}, {0x1A55, 0x1A5E}, {0x1A60, 0x1A7C}, {0x1A7F, 0x1A7F}, {0x1AB0, 0x1ACE}, {0x1B00, 0x1B04},
  {0x1B34, 0x1B44}, {0x1B6B, 0x1B73}, {0x1B80, 0x1B82}, {0x1BA1, 0x1BAD}, {0x1BE6, 0x1BF3}, {0x1C24, 0x1C37},
  {0x1CD0, 0x1CD2}, {0x1CD4, 0x1CE8}, {0x1CED, 0x1CED}, {0x1CF4, 0x1CF4}, {0x1CF7, 0x1CF9}, {0x1DC0, 0x1DFF},
  {0x20D0, 0x20F0}, {0x2CEF, 0x2CF1}, {0x2D7F, 0x2D7F}, {0x2DE0, 0x2DFF}, {0x302A, 0x302F}, {0x3099, 0x309A},
  {0xA66F, 0xA672}, {0xA674, 0xA67D}, {0xA69E, 0xA69F}, {0xA6F0, 0xA6F1}, {0xA802, 0xA802}, {0xA806, 0xA806},
  {0xA80B, 0xA80B}, {0xA823, 0xA827}, {0xA82C, 0xA82C}, {0xA880, 0xA881}, {0xA8B4, 0xA8C5}, {0xA8E0, 0xA8F1},
  {0xA8FF, 0xA8FF}, {0xA926, 0xA92D}, {0xA947, 0xA953}, {0xA980, 0xA983}, {0xA9B3, 0xA9C0}, {0xA9E5, 0xA9E5},
  {0xAA29, 0xAA36}, {0xAA43, 0xAA43}, {0xAA4C, 0xAA4D}, {0xAA7B, 0xAA7D}, {0xAAB0, 0xAAB0}, {0xAAB2, 0xAAB4},
  {0xAAB7, 0xAAB8}, {0xAABE, 0xAABF}, {0xAAC1, 0xAAC1}, {0xAAEB, 0xAAEF}, {0xAAF5, 0xAAF6}, {0xABE3, 0xABEA},
  {0xABEC, 0xABED}, {0xFB1E, 0xFB1E}, {0xFE00, 0xFE0F}, {0xFE20, 0xFE2F}, {0x101FD, 0x101FD}, {0x102E0, 0x102E0},
  {0x10376, 0x1037A}, {0x10A01, 0x10A03}, {0x10A05, 0x10A06}, {0x10A0C, 0x10A0F}, {0x10A38, 0x10A3A}, {0x10A3F, 0x10A3F},
  {0x10AE5, 0x10AE6}, {0x10D24, 0x10D27}, {0x10EAB, 0x10EAC}, {0x10EFD, 0x10EFF}, {0x10F46, 0x10F50}, {0x10F82, 0x10F85},
  {0x11000, 0x11002}, {0x11038, 0x11046}, {0x11070, 0x11070}, {0x11073, 0x11074}, {0x1107F, 0x11082}, {0x110B0, 0x110BA},
  {0x110C2, 0x110C2}, {0x11100, 0x11102}, {0x11127, 0x11134}, {0x11145, 0x11146}, {0x11173, 0x11173}, {0x11180, 0x11182},
  {0x111B3, 0x111C0}, {0x111C9, 0x111CC}, {0x111CE, 0x111CF}, {0x1122C, 0x11237}, {0x1123E, 0x1123E}, {0x11241, 0x11241},
  {0x112DF, 0x112EA}, {0x11300, 0x11303}, {0x1133B, 0x1133C}, {0x1133E, 0x11344}, {0x11347, 0x11348}, {0x1134B, 0x1134D},
  {0x11357, 0x11357}, {0x11362, 0x11363}, {0x11366, 0x1136C}, {0x11370, 0x11374}, {0x11435, 0x11446}, {0x1145E, 0x1145E},
  {0x114B0, 0x114C3}, {0x115AF, 0x115B5}, {0x115B8, 0x115C0}, {0x115DC, 0x115DD}, {0x11630, 0x11640}, {0x116AB, 0x116B7},
  {0x1171D, 0x1172B}, {0x1182C, 0x1183A}, {0x11930, 0x11935}, {0x11937, 0x11938}, {0x1193B, 0x1193E}, {0x11940, 0x11940},
  {0x11942, 0x11943}, {0x119D1, 0x119D7}, {0x119DA, 0x119E0}, {0x119E4, 0x119E4}, {0x11A01, 0x11A0A}, {0x11A33, 0x11A39},
  {0x11A3B, 0x11A3E}, {0x11A47, 0x11A47}, {0x11A51, 0x11A5B}, {0x11A8A, 0x11A99}, {0x11C2F, 0x11C36}, {0x11C38, 0x11C3F},
  {0x11C92, 0x11CA7}, {0x11CA9, 0x11CB6}, {0x11D31, 0x11D36}, {0x11D3A, 0x11D3A}, {0x11D3C, 0x11D3D}, {0x11D3F, 0x11D45},
  {0x11D47, 0x11D47}, {0x11D8A, 0x11D8E}, {0x11D90, 0x11D91}, {0x11D93, 0x11D97}, {0x11EF3, 0x11EF6}, {0x11F00, 0x11F01},
  {0x11F03, 0x11F03}, {0x11F34, 0x11F3A}, {0x11F3E, 0x11F42}, {0x13440, 0x13440}, {0x13447, 0x13455}, {0x16AF0, 0x16AF4},
  {0x16B30, 0x16B36}, {0x16F4F, 0x16F4F}, {0x16F51, 0x16F87}, {0x16F8F, 0x16F92}, {0x16FE4, 0x16FE4}, {0x16FF0, 0x16FF1},
  {0x1BC9D, 0x1BC9E}, {0x1CF00, 0x1CF2D}, {0x1CF30, 0x1CF46}, {0x1D165, 0x1D169}, {0x1D16D, 0x1D172}, {0x1D17B, 0x1D182},
  {0x1D185, 0x1D18B}, {0x1D1AA, 0x1D1AD}, {0x1D242, 0x1D244}, {0x1DA00, 0x1DA36}, {0x1DA3B, 0x1DA6C}, {0x1DA75, 0x1DA75},
  {0x1DA84, 0x1DA84}, {0x1DA9B, 0x1DA9F}, {0x1DAA1, 0x1DAAF}, {0x1E000, 0x1E006}, {0x1E008, 0x1E018}, {0x1E01B, 0x1E021},
  {0x1E023, 0x1E024}, {0x1E026, 0x1E02A}, {0x1E08F, 0x1E08F}, {0x1E130, 0x1E136}, {0x1E2AE, 0x1E2AE}, {0x1E2EC, 0x1E2EF},
  {0x1E4EC, 0x1E4EF}, {0x1E8D0, 0x1E8D6}, {0x1E944, 0x1E94A}, {0xE0100, 0xE01EF},
};
static constexpr CpRange kUniN[] = {
  {0x30, 0x39}, {0xB2, 0xB3}, {0xB9, 0xB9}, {0xBC, 0xBE}, {0x660, 0x669}, {0x6F0, 0x6F9},
  {0x7C0, 0x7C9}, {0x966, 0x96F}, {0x9E6, 0x9EF}, {0x9F4, 0x9F9}, {0xA66, 0xA6F}, {0xAE6, 0xAEF},
  {0xB66, 0xB6F}, {0xB72, 0xB77}, {0xBE6, 0xBF2}, {0xC66, 0xC6F}, {0xC78, 0xC7E}, {0xCE6, 0xCEF},
  {0xD58, 0xD5E}, {0xD66, 0xD78}, {0xDE6, 0xDEF}, {0xE50, 0xE59}, {0xED0, 0xED9}, {0xF20, 0xF33},
  {0x1040, 0x1049}, {0x1090, 0x1099}, {0x1369, 0x137C}, {0x16EE, 0x16F0}, {0x17E0, 0x17E9}, {0x17F0, 0x17F9},
  {0x1810, 0x1819}, {0x1946, 0x194F}, {0x19D0, 0x19DA}, {0x1A80, 0x1A89}, {0x1A90, 0x1A99}, {0x1B50, 0x1B59},
  {0x1BB0, 0x1BB9}, {0x1C40, 0x1C49}, {0x1C50, 0x1C59}, {0x2070, 0x2070}, {0x2074, 0x2079}, {0x2080, 0x2089},
  {0x2150, 0x2182}, {0x2185, 0x2189}, {0x2460, 0x249B}, {0x24EA, 0x24FF}, {0x2776, 0x2793}, {0x2CFD, 0x2CFD},
  {0x3007, 0x3007}, {0x3021, 0x3029}, {0x3038, 0x303A}, {0x3192, 0x3195}, {0x3220, 0x3229}, {0x3248, 0x324F},
  {0x3251, 0x325F}, {0x3280, 0x3289}, {0x32B1, 0x32BF}, {0xA620, 0xA629}, {0xA6E6, 0xA6EF}, {0xA830, 0xA835},
  {0xA8D0, 0xA8D9}, {0xA900, 0xA909}, {0xA9D0, 0xA9D9}, {0xA9F0, 0xA9F9}, {0xAA50, 0xAA59}, {0xABF0, 0xABF9},
  {0xFF10, 0xFF19}, {0x10107, 0x10133}, {0x10140, 0x10178}, {0x1018A, 0x1018B}, {0x102E1, 0x102FB}, {0x10320, 0x10323},
  {0x10341, 0x10341}, {0x1034A, 0x1034A}, {0x103D1, 0x103D5}, {0x104A0, 0x104A9}, {0x10858, 0x1085F}, {0x10879, 0x1087F},
  {0x108A7, 0x108AF}, {0x108FB, 0x108FF}, {0x10916, 0x1091B}, {0x109BC, 0x109BD}, {0x109C0, 0x109CF}, {0x109D2, 0x109FF},
  {0x10A40, 0x10A48}, {0x10A7D, 0x10A7E}, {0x10A9D, 0x10A9F}, {0x10AEB, 0x10AEF}, {0x10B58, 0x10B5F}, {0x10B78, 0x10B7F},
  {0x10BA9, 0x10BAF}, {0x10CFA, 0x10CFF}, {0x10D30, 0x10D39}, {0x10E60, 0x10E7E}, {0x10F1D, 0x10F26}, {0x10F51, 0x10F54},
  {0x10FC5, 0x10FCB}, {0x11052, 0x1106F}, {0x110F0, 0x110F9}, {0x11136, 0x1113F}, {0x111D0, 0x111D9}, {0x111E1, 0x111F4},
  {0x112F0, 0x112F9}, {0x11450, 0x11459}, {0x114D0, 0x114D9}, {0x11650, 0x11659}, {0x116C0, 0x116C9}, {0x11730, 0x1173B},
  {0x118E0, 0x118F2}, {0x11950, 0x11959}, {0x11C50, 0x11C6C}, {0x11D50, 0x11D59}, {0x11DA0, 0x11DA9}, {0x11F50, 0x11F59},
  {0x11FC0, 0x11FD4}, {0x12400, 0x1246E}, {0x16A60, 0x16A69}, {0x16AC0, 0x16AC9}, {0x16B50, 0x16B59}, {0x16B5B, 0x16B61},
  {0x16E80, 0x16E96}, {0x1D2C0, 0x1D2D3}, {0x1D2E0, 0x1D2F3}, {0x1D360, 0x1D378}, {0x1D7CE, 0x1D7FF}, {0x1E140, 0x1E149},
  {0x1E2F0, 0x1E2F9}, {0x1E4F0, 0x1E4F9}, {0x1E8C7, 0x1E8CF}, {0x1E950, 0x1E959}, {0x1EC71, 0x1ECAB}, {0x1ECAD, 0x1ECAF},
  {0x1ECB1, 0x1ECB4}, {0x1ED01, 0x1ED2D}, {0x1ED2F, 0x1ED3D}, {0x1F100, 0x1F10C}, {0x1FBF0, 0x1FBF9},
};
static constexpr CpRange kUniP[] = {
  {0x21, 0x23}, {0x25, 0x2A}, {0x2C, 0x2F}, {0x3A, 0x3B}, {0x3F, 0x40}, {0x5B, 0x5D},
  {0x5F, 0x5F}, {0x7B, 0x7B}, {0x7D, 0x7D}, {0xA1, 0xA1}, {0xA7, 0xA7}, {0xAB, 0xAB},
  {0xB6, 0xB7}, {0xBB, 0xBB}, {0xBF, 0xBF}, {0x37E, 0x37E}, {0x387, 0x387}, {0x55A, 0x55F},
  {0x589, 0x58A}, {0x5BE, 0x5BE}, {0x5C0, 0x5C0}, {0x5C3, 0x5C3}, {0x5C6, 0x5C6}, {0x5F3, 0x5F4},
  {0x609, 0x60A}, {0x60C, 0x60D}, {0x61B, 0x61B}, {0x61D, 0x61F}, {0x66A, 0x66D}, {0x6D4, 0x6D4},
  {0x700, 0x70D}, {0x7F7, 0x7F9}, {0x830, 0x83E}, {0x85E, 0x85E}, {0x964, 0x965}, {0x970, 0x970},
  {0x9FD, 0x9FD}, {0xA76, 0xA76}, {0xAF0, 0xAF0}, {0xC77, 0xC77}, {0xC84, 0xC84}, {0xDF4, 0xDF4},
  {0xE4F, 0xE4F}, {0xE5A, 0xE5B}, {0xF04, 0xF12}, {0xF14, 0xF14}, {0xF3A, 0xF3D}, {0xF85, 0xF85},
  {0xFD0, 0xFD4}, {0xFD9, 0xFDA}, {0x104A, 0x104F}, {0x10FB, 0x10FB}, {0x1360, 0x1368}, {0x1400, 0x1400},
  {0x166E, 0x166E}, {0x169B, 0x169C}, {0x16EB, 0x16ED}, {0x1735, 0x1736}, {0x17D4, 0x17D6}, {0x17D8, 0x17DA},
  {0x1800, 0x180A}, {0x1944, 0x1945}, {0x1A1E, 0x1A1F}, {0x1AA0, 0x1AA6}, {0x1AA8, 0x1AAD}, {0x1B5A, 0x1B60},
  {0x1B7D, 0x1B7E}, {0x1BFC, 0x1BFF}, {0x1C3B, 0x1C3F}, {0x1C7E, 0x1C7F}, {0x1CC0, 0x1CC7}, {0x1CD3, 0x1CD3},
  {0x2010, 0x2027}, {0x2030, 0x2043}, {0x2045, 0x2051}, {0x2053, 0x205E}, {0x207D, 0x207E}, {0x208D, 0x208E},
  {0x2308, 0x230B}, {0x2329, 0x232A}, {0x2768, 0x2775}, {0x27C5, 0x27C6}, {0x27E6, 0x27EF}, {0x2983, 0x2998},
  {0x29D8, 0x29DB}, {0x29FC, 0x29FD}, {0x2CF9, 0x2CFC}, {0x2CFE, 0x2CFF}, {0x2D70, 0x2D70}, {0x2E00, 0x2E2E},
  {0x2E30, 0x2E4F}, {0x2E52, 0x2E5D}, {0x3001, 0x3003}, {0x3008, 0x3011}, {0x3014, 0x301F}, {0x3030, 0x3030},
  {0x303D, 0x303D}, {0x30A0, 0x30A0}, {0x30FB, 0x30FB}, {0xA4FE, 0xA4FF}, {0xA60D, 0xA60F}, {0xA673, 0xA673},
  {0xA67E, 0xA67E}, {0xA6F2, 0xA6F7}, {0xA874, 0xA877}, {0xA8CE, 0xA8CF}, {0xA8F8, 0xA8FA}, {0xA8FC, 0xA8FC},
  {0xA92E, 0xA92F}, {0xA95F, 0xA95F}, {0xA9C1, 0xA9CD}, {0xA9DE, 0xA9DF}, {0xAA5C, 0xAA5F}, {0xAADE, 0xAADF},
  {0xAAF0, 0xAAF1}, {0xABEB, 0xABEB}, {0xFD3E, 0xFD3F}, {0xFE10, 0xFE19}, {0xFE30, 0xFE52}, {0xFE54, 0xFE61},
  {0xFE63, 0xFE63}, {0xFE68, 0xFE68}, {0xFE6A, 0xFE6B}, {0xFF01, 0xFF03}, {0xFF05, 0xFF0A}, {0xFF0C, 0xFF0F},
  {0xFF1A, 0xFF1B}, {0xFF1F, 0xFF20}, {0xFF3B, 0xFF3D}, {0xFF3F, 0xFF3F}, {0xFF5B, 0xFF5B}, {0xFF5D, 0xFF5D},
  {0xFF5F, 0xFF65}, {0x10100, 0x10102}, {0x1039F, 0x1039F}, {0x103D0, 0x103D0}, {0x1056F, 0x1056F}, {0x10857, 0x10857},
  {0x1091F, 0x1091F}, {0x1093F, 0x1093F}, {0x10A50, 0x10A58}, {0x10A7F, 0x10A7F}, {0x10AF0, 0x10AF6}, {0x10B39, 0x10B3F},
  {0x10B99, 0x10B9C}, {0x10EAD, 0x10EAD}, {0x10F55, 0x10F59}, {0x10F86, 0x10F89}, {0x11047, 0x1104D}, {0x110BB, 0x110BC},
  {0x110BE, 0x110C1}, {0x11140, 0x11143}, {0x11174, 0x11175}, {0x111C5, 0x111C8}, {0x111CD, 0x111CD}, {0x111DB, 0x111DB},
  {0x111DD, 0x111DF}, {0x11238, 0x1123D}, {0x112A9, 0x112A9}, {0x1144B, 0x1144F}, {0x1145A, 0x1145B}, {0x1145D, 0x1145D},
  {0x114C6, 0x114C6}, {0x115C1, 0x115D7}, {0x11641, 0x11643}, {0x11660, 0x1166C}, {0x116B9, 0x116B9}, {0x1173C, 0x1173E},
  {0x1183B, 0x1183B}, {0x11944, 0x11946}, {0x119E2, 0x119E2}, {0x11A3F, 0x11A46}, {0x11A9A, 0x11A9C}, {0x11A9E, 0x11AA2},
  {0x11B00, 0x11B09}, {0x11C41, 0x11C45}, {0x11C70, 0x11C71}, {0x11EF7, 0x11EF8}, {0x11F43, 0x11F4F}, {0x11FFF, 0x11FFF},
  {0x12470, 0x12474}, {0x12FF1, 0x12FF2}, {0x16A6E, 0x16A6F}, {0x16AF5, 0x16AF5}, {0x16B37, 0x16B3B}, {0x16B44, 0x16B44},
  {0x16E97, 0x16E9A}, {0x16FE2, 0x16FE2}, {0x1BC9F, 0x1BC9F}, {0x1DA87, 0x1DA8B}, {0x1E95E, 0x1E95F},
};
static constexpr CpRange kUniS[] = {
  {0x24, 0x24}, {0x2B, 0x2B}, {0x3C, 0x3E}, {0x5E, 0x5E}, {0x60, 0x60}, {0x7C, 0x7C},
  {0x7E, 0x7E}, {0xA2, 0xA6}, {0xA8, 0xA9}, {0xAC, 0xAC}, {0xAE, 0xB1}, {0xB4, 0xB4},
  {0xB8, 0xB8}, {0xD7, 0xD7}, {0xF7, 0xF7}, {0x2C2, 0x2C5}, {0x2D2, 0x2DF}, {0x2E5, 0x2EB},
  {0x2ED, 0x2ED}, {0x2EF, 0x2FF}, {0x375, 0x375}, {0x384, 0x385}, {0x3F6, 0x3F6}, {0x482, 0x482},
  {0x58D, 0x58F}, {0x606, 0x608}, {0x60B, 0x60B}, {0x60E, 0x60F}, {0x6DE, 0x6DE}, {0x6E9, 0x6E9},
  {0x6FD, 0x6FE}, {0x7F6, 0x7F6}, {0x7FE, 0x7FF}, {0x888, 0x888}, {0x9F2, 0x9F3}, {0x9FA, 0x9FB},
  {0xAF1, 0xAF1}, {0xB70, 0xB70}, {0xBF3, 0xBFA}, {0xC7F, 0xC7F}, {0xD4F, 0xD4F}, {0xD79, 0xD79},
  {0xE3F, 0xE3F}, {0xF01, 0xF03}, {0xF13, 0xF13}, {0xF15, 0xF17}, {0xF1A, 0xF1F}, {0xF34, 0xF34},
  {0xF36, 0xF36}, {0xF38, 0xF38}, {0xFBE, 0xFC5}, {0xFC7, 0xFCC}, {0xFCE, 0xFCF}, {0xFD5, 0xFD8},
  {0x109E, 0x109F}, {0x1390, 0x1399}, {0x166D, 0x166D}, {0x17DB, 0x17DB}, {0x1940, 0x1940}, {0x19DE, 0x19FF},
  {0x1B61, 0x1B6A}, {0x1B74, 0x1B7C}, {0x1FBD, 0x1FBD}, {0x1FBF, 0x1FC1}, {0x1FCD, 0x1FCF}, {0x1FDD, 0x1FDF},
  {0x1FED, 0x1FEF}, {0x1FFD, 0x1FFE}, {0x2044, 0x2044}, {0x2052, 0x2052}, {0x207A, 0x207C}, {0x208A, 0x208C},
  {0x20A0, 0x20C0}, {0x2100, 0x2101}, {0x2103, 0x2106}, {0x2108, 0x2109}, {0x2114, 0x2114}, {0x2116, 0x2118},
  {0x211E, 0x2123}, {0x2125, 0x2125}, {0x2127, 0x2127}, {0x2129, 0x2129}, {0x212E, 0x212E}, {0x213A, 0x213B},
  {0x2140, 0x2144}, {0x214A, 0x214D}, {0x214F, 0x214F}, {0x218A, 0x218B}, {0x2190, 0x2307}, {0x230C, 0x2328},
  {0x232B, 0x2426}, {0x2440, 0x244A}, {0x249C, 0x24E9}, {0x2500, 0x2767}, {0x2794, 0x27C4}, {0x27C7, 0x27E5},
  {0x27F0, 0x2982}, {0x2999, 0x29D7}, {0x29DC, 0x29FB}, {0x29FE, 0x2B73}, {0x2B76, 0x2B95}, {0x2B97, 0x2BFF},
  {0x2CE5, 0x2CEA}, {0x2E50, 0x2E51}, {0x2E80, 0x2E99}, {0x2E9B, 0x2EF3}, {0x2F00, 0x2FD5}, {0x2FF0, 0x2FFB},
  {0x3004, 0x3004}, {0x3012, 0x3013}, {0x3020, 0x3020}, {0x3036, 0x3037}, {0x303E, 0x303F}, {0x309B, 0x309C},
  {0x3190, 0x3191}, {0x3196, 0x319F}, {0x31C0, 0x31E3}, {0x3200, 0x321E}, {0x322A, 0x3247}, {0x3250, 0x3250},
  {0x3260, 0x327F}, {0x328A, 0x32B0}, {0x32C0, 0x33FF}, {0x4DC0, 0x4DFF}, {0xA490, 0xA4C6}, {0xA700, 0xA716},
  {0xA720, 0xA721}, {0xA789, 0xA78A}, {0xA828, 0xA82B}, {0xA836, 0xA839}, {0xAA77, 0xAA79}, {0xAB5B, 0xAB5B},
  {0xAB6A, 0xAB6B}, {0xFB29, 0xFB29}, {0xFBB2, 0xFBC2}, {0xFD40, 0xFD4F}, {0xFDCF, 0xFDCF}, {0xFDFC, 0xFDFF},
  {0xFE62, 0xFE62}, {0xFE64, 0xFE66}, {0xFE69, 0xFE69}, {0xFF04, 0xFF04}, {0xFF0B, 0xFF0B}, {0xFF1C, 0xFF1E},
  {0xFF3E, 0xFF3E}, {0xFF40, 0xFF40}, {0xFF5C, 0xFF5C}, {0xFF5E, 0xFF5E}, {0xFFE0, 0xFFE6}, {0xFFE8, 0xFFEE},
  {0xFFFC, 0xFFFD}, {0x10137, 0x1013F}, {0x10179, 0x10189}, {0x1018C, 0x1018E}, {0x10190, 0x1019C}, {0x101A0, 0x101A0},
  {0x101D0, 0x101FC}, {0x10877, 0x10878}, {0x10AC8, 0x10AC8}, {0x1173F, 0x1173F}, {0x11FD5, 0x11FF1}, {0x16B3C, 0x16B3F},
  {0x16B45, 0x16B45}, {0x1BC9C, 0x1BC9C}, {0x1CF50, 0x1CFC3}, {0x1D000, 0x1D0F5}, {0x1D100, 0x1D126}, {0x1D129, 0x1D164},
  {0x1D16A, 0x1D16C}, {0x1D183, 0x1D184}, {0x1D18C, 0x1D1A9}, {0x1D1AE, 0x1D1EA}, {0x1D200, 0x1D241}, {0x1D245, 0x1D245},
  {0x1D300, 0x1D356}, {0x1D6C1, 0x1D6C1}, {0x1D6DB, 0x1D6DB}, {0x1D6FB, 0x1D6FB}, {0x1D715, 0x1D715}, {0x1D735, 0x1D735},
  {0x1D74F, 0x1D74F}, {0x1D76F, 0x1D76F}, {0x1D789, 0x1D789}, {0x1D7A9, 0x1D7A9}, {0x1D7C3, 0x1D7C3}, {0x1D800, 0x1D9FF},
  {0x1DA37, 0x1DA3A}, {0x1DA6D, 0x1DA74}, {0x1DA76, 0x1DA83}, {0x1DA85, 0x1DA86}, {0x1E14F, 0x1E14F}, {0x1E2FF, 0x1E2FF},
  {0x1ECAC, 0x1ECAC}, {0x1ECB0, 0x1ECB0}, {0x1ED2E, 0x1ED2E}, {0x1EEF0, 0x1EEF1}, {0x1F000, 0x1F02B}, {0x1F030, 0x1F093},
  {0x1F0A0, 0x1F0AE}, {0x1F0B1, 0x1F0BF}, {0x1F0C1, 0x1F0CF}, {0x1F0D1, 0x1F0F5}, {0x1F10D, 0x1F1AD}, {0x1F1E6, 0x1F202},
  {0x1F210, 0x1F23B}, {0x1F240, 0x1F248}, {0x1F250, 0x1F251}, {0x1F260, 0x1F265}, {0x1F300, 0x1F6D7}, {0x1F6DC, 0x1F6EC},
  {0x1F6F0, 0x1F6FC}, {0x1F700, 0x1F776}, {0x1F77B, 0x1F7D9}, {0x1F7E0, 0x1F7EB}, {0x1F7F0, 0x1F7F0}, {0x1F800, 0x1F80B},
  {0x1F810, 0x1F847}, {0x1F850, 0x1F859}, {0x1F860, 0x1F887}, {0x1F890, 0x1F8AD}, {0x1F8B0, 0x1F8B1}, {0x1F900, 0x1FA53},
  {0x1FA60, 0x1FA6D}, {0x1FA70, 0x1FA7C}, {0x1FA80, 0x1FA88}, {0x1FA90, 0x1FABD}, {0x1FABF, 0x1FAC5}, {0x1FACE, 0x1FADB},
  {0x1FAE0, 0x1FAE8}, {0x1FAF0, 0x1FAF8}, {0x1FB00, 0x1FB92}, {0x1FB94, 0x1FBCA},
};
static constexpr CpRange kUniWsExtra[] = {
  {0x85, 0x85}, {0xA0, 0xA0}, {0x1680, 0x1680}, {0x2000, 0x200A}, {0x2028, 0x2029}, {0x202F, 0x202F},
  {0x205F, 0x205F}, {0x3000, 0x3000},
};

inline void append_hex4(std::string& out, uint32_t v) {
  static constexpr char kHex[] = "0123456789abcdef";
  out.push_back(kHex[(v >> 12) & 0xF]);
  out.push_back(kHex[(v >> 8) & 0xF]);
  out.push_back(kHex[(v >> 4) & 0xF]);
  out.push_back(kHex[v & 0xF]);
}

inline void append_utf8(std::string& out, uint32_t cp) {
  if (cp <= 0x7F) {
    out.push_back(static_cast<char>(cp));
  } else if (cp <= 0x7FF) {
    out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else if (cp <= 0xFFFF) {
    out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else if (cp <= 0x10FFFF) {
    out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  }
}

inline uint32_t decode_utf8_cp(const char* s, size_t len, size_t& pos) {
  const uint8_t b0 = static_cast<uint8_t>(s[pos]);
  if (b0 < 0x80) { ++pos; return b0; }
  if ((b0 & 0xE0) == 0xC0 && pos + 1 < len) {
    uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
    if ((b1 & 0xC0) == 0x80) {
      uint32_t cp = ((b0 & 0x1Fu) << 6) | (b1 & 0x3Fu);
      if (cp >= 0x80) { pos += 2; return cp; }
    }
  } else if ((b0 & 0xF0) == 0xE0 && pos + 2 < len) {
    uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
    uint8_t b2 = static_cast<uint8_t>(s[pos + 2]);
    if ((b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80) {
      uint32_t cp = ((b0 & 0x0Fu) << 12) | ((b1 & 0x3Fu) << 6) | (b2 & 0x3Fu);
      if (cp >= 0x800 && !(cp >= 0xD800 && cp <= 0xDFFF)) { pos += 3; return cp; }
    }
  } else if ((b0 & 0xF8) == 0xF0 && pos + 3 < len) {
    uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
    uint8_t b2 = static_cast<uint8_t>(s[pos + 2]);
    uint8_t b3 = static_cast<uint8_t>(s[pos + 3]);
    if ((b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80 && (b3 & 0xC0) == 0x80) {
      uint32_t cp = ((b0 & 0x07u) << 18) | ((b1 & 0x3Fu) << 12) | ((b2 & 0x3Fu) << 6) | (b3 & 0x3Fu);
      if (cp >= 0x10000 && cp <= 0x10FFFF) { pos += 4; return cp; }
    }
  }
  ++pos;
  return 0xFFFD;
}

class JsonParser {
 public:
  explicit JsonParser(std::string_view src) : s_(src.data()), n_(src.size()) {}

  bool parse(Json& out, std::string* err) {
    skip_ws();
    if (!parse_value(out, 0)) {
      if (err) *err = err_.empty() ? "JSON parse error" : err_;
      return false;
    }
    skip_ws();
    if (p_ != n_) {
      if (err) *err = "trailing characters after JSON value";
      return false;
    }
    return true;
  }

 private:
  void skip_ws() {
    while (p_ < n_) {
      unsigned char c = static_cast<unsigned char>(s_[p_]);
      if (c == ' ' || c == '\t' || c == '\r' || c == '\n') ++p_;
      else break;
    }
  }
  bool fail(const char* msg) {
    if (err_.empty()) err_ = std::string(msg) + " at offset " + std::to_string(p_);
    return false;
  }
  bool parse_hex4(uint32_t& out) {
    if (p_ + 4 > n_) return fail("truncated unicode escape");
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) {
      char c = s_[p_++];
      v <<= 4;
      if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
      else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
      else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
      else return fail("invalid hex digit");
    }
    out = v;
    return true;
  }
  bool parse_string(std::string& out) {
    if (p_ >= n_ || s_[p_] != '"') return fail("expected '\"'");
    ++p_;
    out.clear();
    size_t run_start = p_;
    while (p_ < n_) {
      unsigned char c = static_cast<unsigned char>(s_[p_]);
      if (c == '"') {
        if (p_ > run_start) out.append(s_ + run_start, p_ - run_start);
        ++p_;
        return true;
      }
      if (c == '\\') {
        if (p_ > run_start) out.append(s_ + run_start, p_ - run_start);
        ++p_;
        if (p_ >= n_) return fail("truncated escape");
        char e = s_[p_++];
        switch (e) {
          case '"':  out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/':  out.push_back('/'); break;
          case 'b':  out.push_back('\b'); break;
          case 'f':  out.push_back('\f'); break;
          case 'n':  out.push_back('\n'); break;
          case 'r':  out.push_back('\r'); break;
          case 't':  out.push_back('\t'); break;
          case 'u': {
            uint32_t cp = 0;
            if (!parse_hex4(cp)) return false;
            if (cp >= 0xD800 && cp <= 0xDBFF && p_ + 2 <= n_ && s_[p_] == '\\' && s_[p_ + 1] == 'u') {
              p_ += 2;
              uint32_t lo = 0;
              if (!parse_hex4(lo)) return false;
              if (lo >= 0xDC00 && lo <= 0xDFFF) {
                cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
              }
            }
            append_utf8(out, cp);
            break;
          }
          default: return fail("invalid escape sequence");
        }
        run_start = p_;
      } else if (c < 0x20) {
        return fail("unescaped control character in string");
      } else {
        ++p_;
      }
    }
    return fail("unterminated string");
  }
  bool parse_number(Json& out) {
    size_t start = p_;
    if (s_[p_] == '-') ++p_;
    if (p_ >= n_) return fail("invalid number");
    if (s_[p_] == '0') ++p_;
    else if (s_[p_] >= '1' && s_[p_] <= '9') { while (p_ < n_ && s_[p_] >= '0' && s_[p_] <= '9') ++p_; }
    else return fail("invalid number");
    bool is_float = false;
    if (p_ < n_ && s_[p_] == '.') {
      is_float = true; ++p_;
      if (p_ >= n_ || s_[p_] < '0' || s_[p_] > '9') return fail("invalid fraction");
      while (p_ < n_ && s_[p_] >= '0' && s_[p_] <= '9') ++p_;
    }
    if (p_ < n_ && (s_[p_] == 'e' || s_[p_] == 'E')) {
      is_float = true; ++p_;
      if (p_ < n_ && (s_[p_] == '+' || s_[p_] == '-')) ++p_;
      if (p_ >= n_ || s_[p_] < '0' || s_[p_] > '9') return fail("invalid exponent");
      while (p_ < n_ && s_[p_] >= '0' && s_[p_] <= '9') ++p_;
    }
    std::string tmp(s_ + start, p_ - start);
    if (!is_float) {
      errno = 0;
      char* endp = nullptr;
      long long iv = std::strtoll(tmp.c_str(), &endp, 10);
      if (errno == 0 && endp == tmp.c_str() + tmp.size()) {
        out = Json::make_int(static_cast<int64_t>(iv));
        return true;
      }
    }
    char* endp = nullptr;
    out = Json::make_double(std::strtod(tmp.c_str(), &endp));
    return true;
  }
  bool parse_value(Json& out, int depth) {
    if (depth > 256) return fail("JSON nesting too deep");
    skip_ws();
    if (p_ >= n_) return fail("unexpected end of JSON");
    char c = s_[p_];
    if (c == '{') {
      ++p_; out = Json::make_object(); skip_ws();
      if (p_ < n_ && s_[p_] == '}') { ++p_; return true; }
      while (true) {
        skip_ws();
        std::string key;
        if (!parse_string(key)) return false;
        skip_ws();
        if (p_ >= n_ || s_[p_] != ':') return fail("expected ':'");
        ++p_;
        Json val;
        if (!parse_value(val, depth + 1)) return false;
        out.obj.emplace_back(std::move(key), std::move(val));
        skip_ws();
        if (p_ >= n_) return fail("unterminated object");
        if (s_[p_] == '}') { ++p_; return true; }
        if (s_[p_] != ',') return fail("expected ',' or '}'");
        ++p_;
      }
    } else if (c == '[') {
      ++p_; out = Json::make_array(); skip_ws();
      if (p_ < n_ && s_[p_] == ']') { ++p_; return true; }
      while (true) {
        Json val;
        if (!parse_value(val, depth + 1)) return false;
        out.arr.push_back(std::move(val));
        skip_ws();
        if (p_ >= n_) return fail("unterminated array");
        if (s_[p_] == ']') { ++p_; return true; }
        if (s_[p_] != ',') return fail("expected ',' or ']'");
        ++p_;
      }
    } else if (c == '"') {
      std::string str;
      if (!parse_string(str)) return false;
      out = Json::make_string(std::move(str));
      return true;
    } else if (c == 't' && p_ + 4 <= n_ && std::memcmp(s_ + p_, "true", 4) == 0) {
      p_ += 4; out = Json::make_bool(true); return true;
    } else if (c == 'f' && p_ + 5 <= n_ && std::memcmp(s_ + p_, "false", 5) == 0) {
      p_ += 5; out = Json::make_bool(false); return true;
    } else if (c == 'n' && p_ + 4 <= n_ && std::memcmp(s_ + p_, "null", 4) == 0) {
      p_ += 4; out = Json::make_null(); return true;
    } else if (c == '-' || (c >= '0' && c <= '9')) {
      return parse_number(out);
    }
    return fail("unexpected token");
  }

  const char* s_;
  size_t n_;
  size_t p_ = 0;
  std::string err_;
};

void dump_json_impl(const Json& v, bool spaced, std::string& out) {
  switch (v.type) {
    case Json::Type::Null: out += "null"; break;
    case Json::Type::Bool: out += v.b ? "true" : "false"; break;
    case Json::Type::Int: {
      char buf[32];
      std::snprintf(buf, sizeof(buf), "%lld", static_cast<long long>(v.i));
      out += buf;
      break;
    }
    case Json::Type::Double: {
      if (!std::isfinite(v.d)) out += "null";
      else {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%.17g", v.d);
        out += buf;
      }
      break;
    }
    case Json::Type::String:
      out.push_back('"'); out += json_escape_string(v.s); out.push_back('"'); break;
    case Json::Type::Array:
      out.push_back('[');
      for (size_t i = 0; i < v.arr.size(); ++i) {
        if (i) out += spaced ? ", " : ",";
        dump_json_impl(v.arr[i], spaced, out);
      }
      out.push_back(']');
      break;
    case Json::Type::Object:
      out.push_back('{');
      for (size_t i = 0; i < v.obj.size(); ++i) {
        if (i) out += spaced ? ", " : ",";
        out.push_back('"'); out += json_escape_string(v.obj[i].first);
        out += spaced ? "\": " : "\":";
        dump_json_impl(v.obj[i].second, spaced, out);
      }
      out.push_back('}');
      break;
  }
}

inline bool is_uni_L(uint32_t cp) {
  if (cp < 0x80) return (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z');
  return in_ranges(cp, kUniL);
}
inline bool is_uni_M(uint32_t cp) { return cp >= 0x80 && in_ranges(cp, kUniM); }
inline bool is_uni_N(uint32_t cp) {
  if (cp < 0x80) return (cp >= '0' && cp <= '9');
  return in_ranges(cp, kUniN);
}
inline bool is_uni_P(uint32_t cp) {
  if (cp < 0x80) {
    return (cp >= 0x21 && cp <= 0x23) || (cp >= 0x25 && cp <= 0x2A) ||
           (cp >= 0x2C && cp <= 0x2F) || cp == ':' || cp == ';' ||
           cp == '?' || cp == '@' || (cp >= 0x5B && cp <= 0x5D) ||
           cp == '_' || cp == '{' || cp == '}';
  }
  return in_ranges(cp, kUniP);
}
inline bool is_uni_S(uint32_t cp) {
  if (cp < 0x80) {
    return cp == '$' || cp == '+' || (cp >= 0x3C && cp <= 0x3E) ||
           cp == '^' || cp == '`' || cp == '|' || cp == '~';
  }
  return in_ranges(cp, kUniS);
}
inline bool is_uni_ws(uint32_t cp) {
  if (cp < 0x80) {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\v' || cp == '\f' || cp == '\r';
  }
  return in_ranges(cp, kUniWsExtra);
}
inline bool is_ascii_punct_alt1(uint32_t cp) {
  return cp >= 0x21 && cp <= 0x7E &&
         !(cp >= '0' && cp <= '9') && !(cp >= 'A' && cp <= 'Z') && !(cp >= 'a' && cp <= 'z');
}
inline bool is_ascii_alpha(uint32_t cp) {
  return (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z');
}
inline bool is_cjk_kana(uint32_t cp) {
  return (cp >= 0x4E00 && cp <= 0x9FA5) || (cp >= 0x3040 && cp <= 0x309F) || (cp >= 0x30A0 && cp <= 0x30FF);
}

struct CpSpan { uint32_t cp; uint32_t byte_start; };
static_assert(sizeof(CpSpan) == 8, "CpSpan must be 8 bytes");

void decode_cps(std::string_view text, std::vector<CpSpan>& out) {
  out.clear();
  const size_t n = text.size();
  if (out.capacity() < n + 1) out.reserve(n + 1);
  const char* data = text.data();
  size_t pos = 0;
  while (pos < n) {
    const uint8_t b = static_cast<uint8_t>(data[pos]);
    if (b < 0x80) {
      out.push_back({b, static_cast<uint32_t>(pos)});
      ++pos;
    } else {
      const uint32_t st = static_cast<uint32_t>(pos);
      const uint32_t cp = decode_utf8_cp(data, n, pos);
      out.push_back({cp, st});
    }
  }
  out.push_back({0u, static_cast<uint32_t>(n)});  // sentinel
}

template <typename EmitFn>
void split_regex3(const std::vector<CpSpan>& cps, size_t lo, size_t hi, EmitFn&& emit) {
  size_t i = lo, gap_start = lo;
  auto flush_gap = [&](size_t end_idx) {
    if (end_idx > gap_start) emit(cps[gap_start].byte_start, cps[end_idx].byte_start);
  };
  while (i < hi) {
    const uint32_t c = cps[i].cp;
    size_t end = i;
    if (is_ascii_punct_alt1(c) && i + 1 < hi && is_ascii_alpha(cps[i + 1].cp)) {
      end = i + 2;
      while (end < hi && is_ascii_alpha(cps[end].cp)) ++end;
    } else if (is_uni_L(c) || is_uni_M(c)) {
      end = i + 1;
      while (end < hi && (is_uni_L(cps[end].cp) || is_uni_M(cps[end].cp))) ++end;
    } else if (c != '\r' && c != '\n' && !is_uni_P(c) && !is_uni_S(c) &&
               i + 1 < hi && (is_uni_L(cps[i + 1].cp) || is_uni_M(cps[i + 1].cp))) {
      end = i + 2;
      while (end < hi && (is_uni_L(cps[end].cp) || is_uni_M(cps[end].cp))) ++end;
    } else if (is_uni_P(c) || is_uni_S(c)) {
      end = i + 1;
      while (end < hi && (is_uni_P(cps[end].cp) || is_uni_S(cps[end].cp))) ++end;
      while (end < hi && (cps[end].cp == '\r' || cps[end].cp == '\n')) ++end;
    } else if (c == ' ' && i + 1 < hi && (is_uni_P(cps[i + 1].cp) || is_uni_S(cps[i + 1].cp))) {
      end = i + 2;
      while (end < hi && (is_uni_P(cps[end].cp) || is_uni_S(cps[end].cp))) ++end;
      while (end < hi && (cps[end].cp == '\r' || cps[end].cp == '\n')) ++end;
    } else if (c == '\r' || c == '\n') {
      end = i + 1;
      while (end < hi && (cps[end].cp == '\r' || cps[end].cp == '\n')) ++end;
    } else if (is_uni_ws(c)) {
      size_t j = i;
      while (j < hi && is_uni_ws(cps[j].cp) && cps[j].cp != '\r' && cps[j].cp != '\n') ++j;
      if (j < hi && (cps[j].cp == '\r' || cps[j].cp == '\n')) {
        end = j + 1;
        while (end < hi && (cps[end].cp == '\r' || cps[end].cp == '\n')) ++end;
      } else {
        end = (j == hi || j - i == 1) ? j : (j - 1);
      }
    }
    if (end > i) {
      flush_gap(i);
      emit(cps[i].byte_start, cps[end].byte_start);
      i = end;
      gap_start = end;
    } else {
      ++i;
    }
  }
  flush_gap(hi);
}

constexpr const char* kImgTok = "<｜deepseek_image｜>";
constexpr const char* kDsmlMarker = "｜DSML｜";

int resolve_effort_budget(const ChatRenderOptions& opts) {
  if (opts.reasoning_effort_int >= 1 && opts.reasoning_effort_int <= 100) {
    return opts.reasoning_effort_int;
  }
  const std::string& e = opts.reasoning_effort;
  if (e.empty() || e == "high" || e == "medium" || e == "xhigh" || e == "none") return 75;
  if (e == "low" || e == "minimal") return 50;
  if (e == "max") return 100;
  char* endp = nullptr;
  long v = std::strtol(e.c_str(), &endp, 10);
  if (endp && *endp == '\0' && v >= 1 && v <= 100) return static_cast<int>(v);
  return 75;
}

std::string qualified_tool_name(std::string name, const std::string& ns_in) {
  std::string ns = ns_in;
  size_t pos = name.find("::");
  if (pos != std::string::npos) {
    if (ns.empty()) ns = name.substr(0, pos);
    name = name.substr(pos + 2);
  }
  return ns.empty() ? name : (ns + "::" + name);
}

std::string render_tools_block(const Json& tool_list) {
  if (!tool_list.is_array() || tool_list.arr.empty()) return {};
  std::string schemas;
  for (size_t i = 0; i < tool_list.arr.size(); ++i) {
    const Json& tool = tool_list.arr[i];
    const Json* fn = tool.find("function");
    if (!fn || !fn->is_object()) fn = &tool;
    std::string ns_name, ns_desc;
    const Json* ns_j = tool.find("namespace");
    if (!ns_j || ns_j->is_null()) ns_j = fn->find("namespace");
    if (ns_j) {
      if (ns_j->is_string()) ns_name = ns_j->s;
      else if (ns_j->is_object()) {
        if (const Json* nn = ns_j->find("name"); nn && nn->is_string()) ns_name = nn->s;
        if (const Json* nd = ns_j->find("description"); nd && nd->is_string()) ns_desc = nd->s;
      }
    }
    Json schema = Json::make_object();
    if (fn->is_object()) {
      for (const auto& kv : fn->obj) {
        if (kv.first != "namespace") schema.set(kv.first, kv.second);
      }
    }
    std::string raw_name;
    if (const Json* nm = fn->find("name"); nm && nm->is_string()) raw_name = nm->s;
    schema.set("name", Json::make_string(qualified_tool_name(raw_name, ns_name)));
    if (!ns_desc.empty()) {
      std::string d;
      if (const Json* fd = fn->find("description"); fd && fd->is_string()) d = fd->s;
      schema.set("description", Json::make_string(ns_desc + "\n" + d));
    }
    if (i > 0) schemas.push_back('\n');
    schemas += json_dump(schema, /*spaced=*/true);
  }

  std::string out =
      "## Tools\n\nYou have access to a set of tools to help answer the user's question. "
      "You can invoke tools by writing a \"<｜DSML｜ calls>\" block like the following:\n\n"
      "<｜DSML｜ calls>\n"
      "<｜DSML｜ invoke name=\"$TOOL_NAME\">\n"
      "<｜DSML｜ parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</｜DSML｜ parameter>\n"
      "...\n"
      "</｜DSML｜ invoke>\n"
      "<｜DSML｜ invoke name=\"$TOOL_NAME2\">\n"
      "...\n"
      "</｜DSML｜ invoke>\n"
      "</｜DSML｜ calls>\n\n"
      "String parameters should be specified as is and set `string=\"true\"`. "
      "For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\n"
      "If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> "
      "BEFORE any tool calls or final response.\n\n"
      "Otherwise, output directly after </think> with tool calls or final response.\n\n"
      "### Available Tool Schemas\n\n";
  out += schemas;
  out += "\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n";
  return out;
}

std::string joined_text_blocks(const Json& blocks) {
  if (!blocks.is_array()) return {};
  std::string out;
  bool first = true;
  for (const Json& b : blocks.arr) {
    if (!b.is_object()) continue;
    const Json* ty = b.find("type");
    if (!ty || !ty->is_string()) continue;
    if (ty->s == "text") {
      if (!first) out += "\n\n";
      first = false;
      if (const Json* tx = b.find("text"); tx && tx->is_string()) out += tx->s;
    } else if (ty->s == "image" || ty->s == "image_url") {
      if (!first) out += "\n\n";
      first = false;
      out += kImgTok;
    }
  }
  return out;
}

std::string unescape_xml_entities(std::string_view s) {
  if (s.find('&') == std::string_view::npos) return std::string(s);
  std::string out;
  out.reserve(s.size());
  for (size_t i = 0; i < s.size(); ++i) {
    if (s[i] == '&') {
      if (s.compare(i, 6, "&quot;") == 0) { out.push_back('"'); i += 5; continue; }
      if (s.compare(i, 6, "&apos;") == 0) { out.push_back('\''); i += 5; continue; }
      if (s.compare(i, 4, "&lt;") == 0) { out.push_back('<'); i += 3; continue; }
      if (s.compare(i, 4, "&gt;") == 0) { out.push_back('>'); i += 3; continue; }
      if (s.compare(i, 5, "&amp;") == 0) { out.push_back('&'); i += 4; continue; }
    }
    out.push_back(s[i]);
  }
  return out;
}

std::string extract_xml_attr(std::string_view tag, std::string_view attr) {
  const size_t n = tag.size();
  size_t pos = 0;
  while (pos + attr.size() + 1 < n) {
    size_t found = tag.find(attr, pos);
    if (found == std::string_view::npos) return {};
    if (found > 0) {
      unsigned char prev = static_cast<unsigned char>(tag[found - 1]);
      if (prev != ' ' && prev != '\t' && prev != '\n' && prev != '\r') {
        pos = found + 1;
        continue;
      }
    }
    size_t eq = found + attr.size();
    while (eq < n && (tag[eq] == ' ' || tag[eq] == '\t')) ++eq;
    if (eq >= n || tag[eq] != '=') {
      pos = found + 1;
      continue;
    }
    ++eq;
    while (eq < n && (tag[eq] == ' ' || tag[eq] == '\t')) ++eq;
    if (eq >= n || (tag[eq] != '"' && tag[eq] != '\'')) {
      pos = found + 1;
      continue;
    }
    const char quote = tag[eq++];
    size_t end = tag.find(quote, eq);
    if (end == std::string_view::npos) return {};
    return unescape_xml_entities(tag.substr(eq, end - eq));
  }
  return {};
}

std::string make_unique_call_id() {
  static std::atomic<uint64_t> g_seq{1};
  thread_local uint64_t tl_seed = []() -> uint64_t {
    std::random_device rd;
    return (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd());
  }();
  uint64_t seq = g_seq.fetch_add(1, std::memory_order_relaxed);
  uint64_t x = seq ^ (tl_seed + 0x9E3779B97F4A7C15ULL);
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  x ^= (x >> 31);
  char buf[24];
  std::snprintf(buf, sizeof(buf), "call_%016llx", static_cast<unsigned long long>(x));
  return std::string(buf);
}

size_t longest_suffix_prefix(std::string_view text, std::string_view tag) {
  size_t max_k = std::min(text.size(), tag.size() - 1);
  for (size_t k = max_k; k > 0; --k) {
    if (text.substr(text.size() - k) == tag.substr(0, k)) return k;
  }
  return 0;
}

}  // namespace

std::string json_escape_string(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (unsigned char c : s) {
    switch (c) {
      case '"':  out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) { out += "\\u"; append_hex4(out, c); }
        else out.push_back(static_cast<char>(c));
        break;
    }
  }
  return out;
}

bool json_parse(std::string_view input, Json& out, std::string* err) {
  JsonParser parser(input);
  return parser.parse(out, err);
}

std::string json_dump(const Json& v, bool spaced) {
  std::string out;
  out.reserve(128);
  dump_json_impl(v, spaced, out);
  return out;
}

std::string Utf8StreamDecoder::push(std::string_view bytes) {
  buf_.append(bytes.data(), bytes.size());
  size_t valid_end = 0;
  const size_t n = buf_.size();
  while (valid_end < n) {
    uint8_t b = static_cast<uint8_t>(buf_[valid_end]);
    size_t need = 1;
    if (b < 0x80) need = 1;
    else if ((b & 0xE0) == 0xC0) need = 2;
    else if ((b & 0xF0) == 0xE0) need = 3;
    else if ((b & 0xF8) == 0xF0) need = 4;
    else { valid_end += 1; continue; }
    if (valid_end + need > n) break;
    valid_end += need;
  }
  std::string out = buf_.substr(0, valid_end);
  buf_.erase(0, valid_end);
  return out;
}

std::string Utf8StreamDecoder::flush() {
  std::string out;
  out.swap(buf_);
  return out;
}

bool ChatRenderOptions::resolved_thinking() const {
  if (!thinking_mode.empty()) return thinking_mode == "thinking";
  if (has_enable_thinking) return enable_thinking;
  if (reasoning_effort == "none") return false;
  return true;
}

int ChatRenderOptions::resolved_budget() const {
  return resolve_effort_budget(*this);
}

std::vector<ParsedToolCall> parse_dsml_tool_calls(std::string_view dsml_block) {
  std::vector<ParsedToolCall> out;
  static constexpr std::string_view kInvokeOpen = "<｜DSML｜ invoke ";
  static constexpr std::string_view kInvokeClose = "</｜DSML｜ invoke>";
  static constexpr std::string_view kParamOpen = "<｜DSML｜ parameter ";
  static constexpr std::string_view kParamClose = "</｜DSML｜ parameter>";

  size_t pos = 0;

  while (true) {
    size_t inv = dsml_block.find(kInvokeOpen, pos);
    if (inv == std::string_view::npos) break;
    size_t tag_end = dsml_block.find('>', inv + kInvokeOpen.size());
    if (tag_end == std::string_view::npos) break;
    std::string_view open_tag = dsml_block.substr(inv, tag_end - inv + 1);
    std::string name = extract_xml_attr(open_tag, "name");
    size_t inv_close = dsml_block.find(kInvokeClose, tag_end + 1);
    if (inv_close == std::string_view::npos) break;
    std::string_view body = dsml_block.substr(tag_end + 1, inv_close - (tag_end + 1));

    Json args = Json::make_object();
    size_t ppos = 0;
    while (true) {
      size_t pm = body.find(kParamOpen, ppos);
      if (pm == std::string_view::npos) break;
      size_t ptag_end = body.find('>', pm + kParamOpen.size());
      if (ptag_end == std::string_view::npos) break;
      std::string_view ptag = body.substr(pm, ptag_end - pm + 1);
      std::string pname = extract_xml_attr(ptag, "name");
      std::string pstr = extract_xml_attr(ptag, "string");
      size_t pm_close = body.find(kParamClose, ptag_end + 1);
      if (pm_close == std::string_view::npos) break;
      std::string_view pval = body.substr(ptag_end + 1, pm_close - (ptag_end + 1));
      if (!pname.empty()) {
        if (pstr == "false") {
          Json parsed;
          if (json_parse(pval, parsed)) args.set(pname, std::move(parsed));
          else args.set(pname, Json::make_string(std::string(pval)));
        } else {
          args.set(pname, Json::make_string(std::string(pval)));
        }
      }
      ppos = pm_close + kParamClose.size();
    }

    if (!name.empty()) {
      ParsedToolCall tc;
      tc.id = make_unique_call_id();
      tc.name = std::move(name);
      tc.arguments_json = json_dump(args, /*spaced=*/false);
      out.push_back(std::move(tc));
    }
    pos = inv_close + kInvokeClose.size();
  }
  return out;
}

namespace {

constexpr std::string_view kDsmlCallsOpen = "<｜DSML｜ calls>";
constexpr std::string_view kDsmlInvokeOpen = "<｜DSML｜ invoke ";

// True if the output stopped partway through `tag`. A shorter piece, such as a lone '<', can be ordinary text.
bool is_cut_tag(std::string_view tail, std::string_view tag) {
  constexpr std::string_view kStart = "<｜DSML｜";
  return tail.size() >= kStart.size() && tag.substr(0, tail.size()) == tail;
}

// For the end of an unclosed calls block, after its last complete call: true if it holds only the start of another call.
bool is_cut_call(std::string_view tail) {
  const size_t p = tail.find_first_not_of(" \r\n\t");
  if (p == std::string_view::npos) return true;
  tail.remove_prefix(p);
  const size_t n = std::min(tail.size(), kDsmlInvokeOpen.size());
  return tail.substr(0, n) == kDsmlInvokeOpen.substr(0, n);
}

}  // namespace

ParsedAssistantOutput parse_assistant_output(std::string_view text, bool started_in_think) {
  ParsedAssistantOutput res;
  std::string_view rest = text;

  if (started_in_think) {
    size_t close = rest.find("</think>");
    if (close != std::string_view::npos) {
      res.reasoning_content = std::string(rest.substr(0, close));
      rest = rest.substr(close + 8);
    } else {
      res.reasoning_content = std::string(rest);
      return res;
    }
  } else if (rest.rfind("<think>", 0) == 0) {
    rest = rest.substr(7);
    size_t close = rest.find("</think>");
    if (close != std::string_view::npos) {
      res.reasoning_content = std::string(rest.substr(0, close));
      rest = rest.substr(close + 8);
    } else {
      res.reasoning_content = std::string(rest);
      return res;
    }
  }

  static constexpr std::string_view kCallsOpen = "<｜DSML｜ calls>";
  static constexpr std::string_view kCallsClose = "</｜DSML｜ calls>";

  std::string content;
  size_t pos = 0;
  while (pos < rest.size()) {
    size_t copen = rest.find(kCallsOpen, pos);
    if (copen == std::string_view::npos) {
      std::string_view tail = rest.substr(pos);
      if (const size_t lt = tail.rfind('<'); lt != std::string_view::npos && is_cut_tag(tail.substr(lt), kCallsOpen)) {
        tail = tail.substr(0, lt);
        res.cut_off = true;
      }
      content.append(tail);
      break;
    }
    content.append(rest.data() + pos, copen - pos);
    size_t cclose = rest.find(kCallsClose, copen + kCallsOpen.size());
    if (cclose == std::string_view::npos) {
      // The output ended inside the block. Keep the calls that are complete.
      static constexpr std::string_view kInvokeClose = "</｜DSML｜ invoke>";
      const std::string_view block = rest.substr(copen);
      auto calls = parse_dsml_tool_calls(block);
      if (calls.empty()) {
        if (is_cut_call(block.substr(kCallsOpen.size()))) res.cut_off = true;
        else content.append(block);
      } else {
        const std::string_view tail = block.substr(block.rfind(kInvokeClose) + kInvokeClose.size());
        res.cut_off = tail.find("<｜DSML｜") != std::string_view::npos;
        for (auto& tc : calls) res.tool_calls.push_back(std::move(tc));
      }
      break;
    }
    std::string_view block = rest.substr(copen, (cclose + kCallsClose.size()) - copen);
    auto calls = parse_dsml_tool_calls(block);
    if (calls.empty()) {
      content.append(block.data(), block.size());
    } else {
      for (auto& tc : calls) {
        tc.id = make_unique_call_id();
        res.tool_calls.push_back(std::move(tc));
      }
    }
    pos = cclose + kCallsClose.size();
  }
  if (!res.tool_calls.empty() || res.cut_off) {
    while (!content.empty() && (content.back() == '\n' || content.back() == '\r')) content.pop_back();
  }
  res.content = std::move(content);
  return res;
}

StreamingOutputParser::StreamingOutputParser(bool started_in_think) { reset(started_in_think); }

void StreamingOutputParser::reset(bool started_in_think) {
  in_think_ = started_in_think;
  in_dsml_ = false;
  at_start_ = !started_in_think;
  cut_off_ = false;
  next_tc_idx_ = 0;
  pending_.clear();
  dsml_buf_.clear();
  dsml_state_ = Dsml::Block;
  block_has_call_ = false;
}

void StreamingOutputParser::add_args(Chunk& out, std::string_view text) {
  if (text.empty()) return;
  const int idx = next_tc_idx_ - 1;
  if (out.tool_calls.empty() || out.tool_calls.back().index != idx) {
    out.tool_calls.emplace_back();
    out.tool_calls.back().index = idx;
  }
  out.tool_calls.back().args.append(text);
}

void StreamingOutputParser::end_call(Chunk& out) {
  add_args(out, first_param_ ? "{}" : "}");
  out.tool_calls.back().end = true;
  dsml_state_ = Dsml::Block;
}

// Handles one tag or piece of text inside a calls block. Returns false when it needs more input.
bool StreamingOutputParser::push_dsml(Chunk& out) {
  static constexpr std::string_view kCallsClose = "</｜DSML｜ calls>";
  static constexpr std::string_view kInvokeOpen = "<｜DSML｜ invoke ";
  static constexpr std::string_view kInvokeClose = "</｜DSML｜ invoke>";
  static constexpr std::string_view kParamOpen = "<｜DSML｜ parameter ";
  static constexpr std::string_view kParamClose = "</｜DSML｜ parameter>";
  constexpr size_t npos = std::string::npos;

  if (dsml_state_ == Dsml::Param) {
    const size_t close = pending_.find(kParamClose);
    const size_t n = (close != npos) ? close : pending_.size() - longest_suffix_prefix(pending_, kParamClose);
    const std::string_view text = std::string_view(pending_).substr(0, n);
    if (param_is_json_) param_buf_.append(text);
    else if (!param_name_.empty()) add_args(out, json_escape_string(text));
    if (close == npos) {
      pending_.erase(0, n);
      return false;
    }
    if (!param_name_.empty()) {
      if (param_is_json_) {
        Json v;
        if (!json_parse(param_buf_, v)) v = Json::make_string(param_buf_);
        add_args(out, (first_param_ ? "{\"" : ",\"") + json_escape_string(param_name_) + "\":" + json_dump(v));
      } else {
        add_args(out, "\"");
      }
      first_param_ = false;
    }
    pending_.erase(0, close + kParamClose.size());
    dsml_state_ = Dsml::Invoke;
    return true;
  }

  const bool in_invoke = (dsml_state_ == Dsml::Invoke);
  const std::string_view open_tag = in_invoke ? kParamOpen : kInvokeOpen;
  const size_t open = pending_.find(open_tag);
  const size_t inv_close = in_invoke ? pending_.find(kInvokeClose) : npos;
  const size_t calls_close = pending_.find(kCallsClose);
  const size_t first = std::min({open, inv_close, calls_close});
  auto drop = [&](size_t n) {
    if (!block_has_call_) dsml_buf_.append(pending_, 0, n);
    pending_.erase(0, n);
  };

  if (first == npos) {
    const size_t hold = std::max({longest_suffix_prefix(pending_, open_tag),
                                  longest_suffix_prefix(pending_, kInvokeClose),
                                  longest_suffix_prefix(pending_, kCallsClose)});
    drop(pending_.size() - hold);
    return false;
  }
  if (first == inv_close) {
    end_call(out);
    drop(inv_close + kInvokeClose.size());
    return true;
  }
  if (first == calls_close) {
    if (in_invoke) end_call(out);
    drop(calls_close + kCallsClose.size());
    if (!block_has_call_) out.content_delta.append(dsml_buf_);
    dsml_buf_.clear();
    in_dsml_ = false;
    return true;
  }

  const size_t gt = pending_.find('>', open + open_tag.size());
  if (gt == npos) return false;
  const std::string tag = pending_.substr(open, gt - open + 1);
  std::string name = extract_xml_attr(tag, "name");
  if (in_invoke) {
    param_name_ = std::move(name);
    param_is_json_ = (extract_xml_attr(tag, "string") == "false");
    param_buf_.clear();
    if (!param_is_json_ && !param_name_.empty()) {
      add_args(out, (first_param_ ? "{\"" : ",\"") + json_escape_string(param_name_) + "\":\"");
    }
    dsml_state_ = Dsml::Param;
  } else if (!name.empty()) {
    ToolCallDelta d;
    d.index = next_tc_idx_++;
    d.begin = true;
    d.id = make_unique_call_id();
    d.name = std::move(name);
    out.tool_calls.push_back(std::move(d));
    block_has_call_ = true;
    first_param_ = true;
    dsml_state_ = Dsml::Invoke;
  }
  drop(gt + 1);
  return true;
}

void StreamingOutputParser::enter_think_now() {
  in_think_ = true;
  at_start_ = false;
}

StreamingOutputParser::Chunk StreamingOutputParser::close_think_now() {
  Chunk out;
  if (in_think_) {
    out.reasoning_delta.swap(pending_);
    in_think_ = false;
    at_start_ = false;
  }
  return out;
}

StreamingOutputParser::Chunk StreamingOutputParser::push_token(int32_t tok_id,
                                                               std::string_view text,
                                                               int32_t think_start_id,
                                                               int32_t think_end_id) {
  if (tok_id == think_end_id && in_think_) {
    return close_think_now();
  }
  if (in_think_) {
    Chunk out;
    if (!pending_.empty()) out.reasoning_delta.swap(pending_);
    out.reasoning_delta.append(text.data(), text.size());
    return out;
  }
  if (tok_id == think_start_id && at_start_outside_think() && pending_.empty()) {
    enter_think_now();
    return {};
  }
  return push(text);
}

StreamingOutputParser::Chunk StreamingOutputParser::push(std::string_view text) {
  static constexpr std::string_view kThinkOpen = "<think>";
  static constexpr std::string_view kThinkClose = "</think>";
  static constexpr std::string_view kCallsOpen = "<｜DSML｜ calls>";

  Chunk out;
  pending_.append(text.data(), text.size());

  while (!pending_.empty()) {
    if (in_think_) {
      size_t pos = pending_.find(kThinkClose);
      if (pos != std::string::npos) {
        out.reasoning_delta.append(pending_, 0, pos);
        pending_.erase(0, pos + kThinkClose.size());
        in_think_ = false;
        at_start_ = false;
        continue;
      }
      size_t hold = longest_suffix_prefix(pending_, kThinkClose);
      if (pending_.size() > hold) {
        out.reasoning_delta.append(pending_, 0, pending_.size() - hold);
        pending_.erase(0, pending_.size() - hold);
      }
      break;
    }
    if (in_dsml_) {
      if (!push_dsml(out)) break;
      continue;
    }
    if (at_start_) {
      if (pending_.size() < kThinkOpen.size()) {
        if (kThinkOpen.compare(0, pending_.size(), pending_) == 0) {
          break;
        }
        at_start_ = false;
      } else {
        if (pending_.compare(0, kThinkOpen.size(), kThinkOpen) == 0) {
          pending_.erase(0, kThinkOpen.size());
          in_think_ = true;
          at_start_ = false;
          continue;
        }
        at_start_ = false;
      }
    }
    size_t pos = pending_.find(kCallsOpen);
    if (pos != std::string::npos) {
      out.content_delta.append(pending_, 0, pos);
      dsml_buf_ = kCallsOpen;
      pending_.erase(0, pos + kCallsOpen.size());
      in_dsml_ = true;
      dsml_state_ = Dsml::Block;
      block_has_call_ = false;
      continue;
    }
    size_t hold = longest_suffix_prefix(pending_, kCallsOpen);
    if (pending_.size() > hold) {
      out.content_delta.append(pending_, 0, pending_.size() - hold);
      pending_.erase(0, pending_.size() - hold);
    }
    break;
  }
  return out;
}

StreamingOutputParser::Chunk StreamingOutputParser::finish() {
  Chunk out;
  if (in_think_) out.reasoning_delta.swap(pending_);
  else if (in_dsml_) {
    if (!block_has_call_) {
      const std::string block = dsml_buf_ + pending_;
      if (is_cut_call(std::string_view(block).substr(kDsmlCallsOpen.size()))) cut_off_ = true;
      else out.content_delta = block;
    } else if (dsml_state_ != Dsml::Block) {
      // Generation stopped inside a call. End it without completing the JSON.
      cut_off_ = true;
      ToolCallDelta d;
      d.index = next_tc_idx_ - 1;
      d.end = true;
      out.tool_calls.push_back(std::move(d));
    } else if (is_cut_tag(std::string_view(pending_).substr(0, kDsmlInvokeOpen.size()), kDsmlInvokeOpen)) {
      cut_off_ = true;  // inside the tag that opens the next call
    }
    pending_.clear();
    dsml_buf_.clear();
    in_dsml_ = false;
  } else if (is_cut_tag(pending_, kDsmlCallsOpen)) {
    cut_off_ = true;
    pending_.clear();
  } else {
    out.content_delta.swap(pending_);
  }
  return out;
}

namespace {

struct DecodedTokenCache {
  size_t vocab_size = 0;
  const std::string* tok_data = nullptr;
  const uint8_t* spec_data = nullptr;
  std::vector<std::string> bytes;
};

struct DecodedCacheStore {
  std::shared_mutex mu;
  std::unordered_map<const Dsv41Tokenizer*, std::shared_ptr<const DecodedTokenCache>> by_tok;
};

DecodedCacheStore& decoded_cache_store() {
  // Intentionally leaked to avoid static destruction order issues during shutdown.
  static DecodedCacheStore* store = new DecodedCacheStore();
  return *store;
}

std::shared_ptr<const DecodedTokenCache> build_decoded_token_cache(
    const std::vector<std::string>& id_to_tok,
    const std::vector<uint8_t>& id_is_special,
    const std::unordered_map<uint32_t, uint8_t>& cp_to_byte) {
  int16_t cp_lut[512];
  std::fill(std::begin(cp_lut), std::end(cp_lut), int16_t{-1});
  for (const auto& kv : cp_to_byte) {
    if (kv.first < 512) cp_lut[kv.first] = static_cast<int16_t>(kv.second);
  }

  auto cache = std::make_shared<DecodedTokenCache>();
  cache->vocab_size = id_to_tok.size();
  cache->tok_data = id_to_tok.data();
  cache->spec_data = id_is_special.data();
  cache->bytes.resize(id_to_tok.size());

  for (size_t id = 0; id < id_to_tok.size(); ++id) {
    const std::string& tok = id_to_tok[id];
    const bool is_spec = (id < id_is_special.size() && id_is_special[id] != 0);
    if (id >= 128000 || is_spec) {
      cache->bytes[id] = tok;
      continue;
    }
    std::string out;
    out.reserve(tok.size());
    size_t pos = 0;
    while (pos < tok.size()) {
      const uint32_t cp = decode_utf8_cp(tok.data(), tok.size(), pos);
      if (cp < 512) {
        if (cp_lut[cp] >= 0) out.push_back(static_cast<char>(static_cast<uint8_t>(cp_lut[cp])));
        else append_utf8(out, cp);
      } else {
        auto it = cp_to_byte.find(cp);
        if (it != cp_to_byte.end()) out.push_back(static_cast<char>(it->second));
        else append_utf8(out, cp);
      }
    }
    cache->bytes[id] = std::move(out);
  }
  return cache;
}

void invalidate_decoded_cache(const Dsv41Tokenizer* tok) {
  auto& store = decoded_cache_store();
  std::unique_lock<std::shared_mutex> lk(store.mu);
  store.by_tok.erase(tok);
}

void install_decoded_cache(const Dsv41Tokenizer* tok,
                           std::shared_ptr<const DecodedTokenCache> cache) {
  auto& store = decoded_cache_store();
  std::unique_lock<std::shared_mutex> lk(store.mu);
  store.by_tok[tok] = std::move(cache);
}

std::shared_ptr<const DecodedTokenCache> get_or_build_decoded_cache(
    const Dsv41Tokenizer* tok,
    const std::vector<std::string>& id_to_tok,
    const std::vector<uint8_t>& id_is_special,
    const std::unordered_map<uint32_t, uint8_t>& cp_to_byte) {
  const size_t n = id_to_tok.size();
  const std::string* td = id_to_tok.data();
  const uint8_t* sd = id_is_special.data();
  auto& store = decoded_cache_store();
  {
    std::shared_lock<std::shared_mutex> lk(store.mu);
    auto it = store.by_tok.find(tok);
    if (it != store.by_tok.end() && it->second &&
        it->second->vocab_size == n &&
        it->second->tok_data == td &&
        it->second->spec_data == sd) {
      return it->second;
    }
  }
  auto cache = build_decoded_token_cache(id_to_tok, id_is_special, cp_to_byte);
  install_decoded_cache(tok, cache);
  return cache;
}

}  // namespace

void Dsv41Tokenizer::init_byte_tables() {
  std::fill(std::begin(byte_to_tok_id_), std::end(byte_to_tok_id_), -1);
  cp_to_byte_.clear();
  int extra = 0;
  for (int b = 0; b < 256; ++b) {
    uint32_t cp = ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255))
                      ? static_cast<uint32_t>(b)
                      : (256u + static_cast<uint32_t>(extra++));
    byte_to_utf8_[b].clear();
    append_utf8(byte_to_utf8_[b], cp);
    cp_to_byte_[cp] = static_cast<uint8_t>(b);
  }
}

void Dsv41Tokenizer::build_added_trie() {
  added_trie_.clear();
  added_trie_.emplace_back();
  for (size_t idx = 0; idx < added_tokens_.size(); ++idx) {
    const auto& at = added_tokens_[idx];
    if (at.content.empty()) continue;
    int32_t cur = 0;
    for (unsigned char ch : at.content) {
      int32_t nxt = -1;
      for (const auto& kv : added_trie_[cur].next) {
        if (kv.first == ch) { nxt = kv.second; break; }
      }
      if (nxt < 0) {
        nxt = static_cast<int32_t>(added_trie_.size());
        added_trie_[cur].next.emplace_back(ch, nxt);
        added_trie_.emplace_back();
      }
      cur = nxt;
    }
    added_trie_[cur].token_idx = static_cast<int32_t>(idx);
  }
  std::fill(std::begin(added_root_next_), std::end(added_root_next_), -1);
  added_root_count_ = 0;
  if (!added_trie_.empty()) {
    for (const auto& kv : added_trie_[0].next) {
      added_root_next_[kv.first] = kv.second;
      if (added_root_count_ < 4) {
        added_root_bytes_[added_root_count_++] = kv.first;
      } else {
        added_root_count_ = 5;
      }
    }
  }
}

bool Dsv41Tokenizer::load(const std::string& model_dir_or_json, std::string* err) {
  loaded_ = false;
  invalidate_decoded_cache(this);
  std::string path = model_dir_or_json;
  if (path.size() < 5 || path.substr(path.size() - 5) != ".json") {
    if (!path.empty() && path.back() != '/') path.push_back('/');
    path += "tokenizer.json";
  }
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) {
    if (err) *err = "failed to open tokenizer file: " + path;
    return false;
  }
  std::ostringstream oss;
  oss << ifs.rdbuf();
  std::string raw = oss.str();

  Json root;
  if (!json_parse(raw, root, err)) return false;

  const Json* model = root.find("model");
  if (!model || !model->is_object()) {
    if (err) *err = "tokenizer.json missing model object";
    return false;
  }
  const Json* vocab = model->find("vocab");
  const Json* merges = model->find("merges");
  if (!vocab || !vocab->is_object() || !merges || !merges->is_array()) {
    if (err) *err = "tokenizer.json missing vocab/merges";
    return false;
  }

  init_byte_tables();
  tok_to_id_.clear();
  tok_to_id_.reserve(vocab->obj.size() * 2 + 2048);
  {
    size_t cap = 1024;
    const size_t need = merges->arr.size() * 2 + 1024;
    while (cap < need) cap <<= 1;
    merge_table_.assign(cap, MergeSlot{});
    merge_mask_ = cap - 1;
  }
  added_tokens_.clear();

  int32_t max_id = -1;
  for (const auto& kv : vocab->obj) {
    int32_t id = static_cast<int32_t>(kv.second.as_int(-1));
    if (id > max_id) max_id = id;
  }
  if (const Json* added = root.find("added_tokens"); added && added->is_array()) {
    added_tokens_.reserve(added->arr.size());
    for (const Json& at : added->arr) {
      if (!at.is_object()) continue;
      const Json* id_j = at.find("id");
      const Json* c_j = at.find("content");
      if (!id_j || !c_j || !c_j->is_string()) continue;
      AddedToken rec;
      rec.id = static_cast<int32_t>(id_j->as_int(-1));
      rec.content = c_j->s;
      if (const Json* sp = at.find("special")) rec.special = sp->as_bool(false);
      if (rec.id > max_id) max_id = rec.id;
      added_tokens_.push_back(std::move(rec));
    }
  }

  vocab_size_ = max_id + 1;
  id_to_tok_.assign(static_cast<size_t>(std::max(0, vocab_size_)), {});
  id_is_special_.assign(static_cast<size_t>(std::max(0, vocab_size_)), 0);

  for (const auto& kv : vocab->obj) {
    int32_t id = static_cast<int32_t>(kv.second.as_int(-1));
    if (id < 0 || id >= vocab_size_) continue;
    id_to_tok_[id] = kv.first;
    tok_to_id_[kv.first] = id;
  }
  for (const auto& at : added_tokens_) {
    if (at.id < 0 || at.id >= vocab_size_) continue;
    id_to_tok_[at.id] = at.content;
    id_is_special_[at.id] = at.special ? 1 : 0;
    tok_to_id_[at.content] = at.id;
  }
  for (int b = 0; b < 256; ++b) {
    auto it = tok_to_id_.find(byte_to_utf8_[b]);
    if (it != tok_to_id_.end()) byte_to_tok_id_[b] = it->second;
  }
  for (size_t rank = 0; rank < merges->arr.size(); ++rank) {
    const Json& m = merges->arr[rank];
    std::string a, b;
    if (m.is_string()) {
      size_t sp = m.s.find(' ');
      if (sp == std::string::npos) continue;
      a = m.s.substr(0, sp);
      b = m.s.substr(sp + 1);
    } else if (m.is_array() && m.arr.size() == 2 && m.arr[0].is_string() && m.arr[1].is_string()) {
      a = m.arr[0].s;
      b = m.arr[1].s;
    } else continue;
    auto ita = tok_to_id_.find(a);
    auto itb = tok_to_id_.find(b);
    if (ita == tok_to_id_.end() || itb == tok_to_id_.end()) continue;
    auto itm = tok_to_id_.find(a + b);
    if (itm == tok_to_id_.end()) continue;
    const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(ita->second)) << 32) |
                         static_cast<uint32_t>(itb->second);
    const uint64_t h = key * 0x9E3779B97F4A7C15ULL;
    size_t idx = static_cast<size_t>((h ^ (h >> 32)) & merge_mask_);
    for (;;) {
      MergeSlot& s = merge_table_[idx];
      if (s.key == key) break;
      if (s.key == ~uint64_t{0}) {
        s.key = key;
        s.rank = static_cast<int32_t>(rank);
        s.merged_id = itm->second;
        break;
      }
      idx = (idx + 1) & merge_mask_;
    }
  }

  build_added_trie();

  auto resolve_id = [&](const char* tok, int32_t fallback) {
    auto it = tok_to_id_.find(tok);
    return (it != tok_to_id_.end()) ? it->second : fallback;
  };
  bos_id_ = resolve_id("<｜begin▁of▁sentence｜>", 0);
  eos_id_ = resolve_id("<｜end▁of▁sentence｜>", 1);
  pad_id_ = resolve_id("<｜▁pad▁｜>", 2);
  system_id_ = resolve_id("<｜System｜>", 128799);
  user_id_ = resolve_id("<｜User｜>", 128803);
  assistant_id_ = resolve_id("<｜Assistant｜>", 128804);
  eot_id_ = resolve_id("<|EOT|>", 128805);
  think_start_id_ = resolve_id("<think>", 128821);
  think_end_id_ = resolve_id("</think>", 128822);
  dsml_id_ = resolve_id("｜DSML｜", 128825);
  image_id_ = resolve_id("<｜deepseek_image｜>", 129264);

  static std::atomic<uint64_t> g_next_cache_gen{1};
  cache_gen_ = g_next_cache_gen.fetch_add(1, std::memory_order_relaxed);
  install_decoded_cache(this, build_decoded_token_cache(id_to_tok_, id_is_special_, cp_to_byte_));
  loaded_ = true;
  return true;
}

bool Dsv41Tokenizer::is_special_id(int32_t id) const {
  return id >= 0 && id < static_cast<int32_t>(id_is_special_.size()) && id_is_special_[id] != 0;
}
int32_t Dsv41Tokenizer::token_to_id(std::string_view token) const {
  auto it = tok_to_id_.find(std::string(token));
  return (it != tok_to_id_.end()) ? it->second : -1;
}
std::string Dsv41Tokenizer::id_to_token(int32_t id) const {
  return (id >= 0 && id < static_cast<int32_t>(id_to_tok_.size())) ? id_to_tok_[id] : std::string{};
}

void Dsv41Tokenizer::match_added_tokens(std::string_view text,
                                        std::vector<std::pair<size_t, size_t>>& spans,
                                        std::vector<int32_t>& ids) const {
  spans.clear();
  ids.clear();
  if (added_trie_.empty() || added_root_count_ == 0 || text.empty()) return;
  const char* data = text.data();
  const size_t n = text.size();
  const bool fast2 = (added_root_count_ == 2);
  const uint8_t b0 = added_root_bytes_[0];
  const uint8_t b1 = added_root_bytes_[1];
  const bool fast1 = (added_root_count_ == 1);
  size_t i = 0;
  while (i < n) {
    if (fast2) {
#if defined(__AVX2__)
      const __m256i v0 = _mm256_set1_epi8(static_cast<char>(b0));
      const __m256i v1 = _mm256_set1_epi8(static_cast<char>(b1));
      while (i + 32 <= n) {
        const __m256i chunk = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i));
        const __m256i m = _mm256_or_si256(_mm256_cmpeq_epi8(chunk, v0), _mm256_cmpeq_epi8(chunk, v1));
        const uint32_t mask = static_cast<uint32_t>(_mm256_movemask_epi8(m));
        if (mask != 0) {
          i += static_cast<size_t>(__builtin_ctz(mask));
          break;
        }
        i += 32;
      }
#endif
      while (i < n) {
        const uint8_t ch = static_cast<uint8_t>(data[i]);
        if (ch == b0 || ch == b1) break;
        ++i;
      }
      if (i >= n) break;
    } else if (fast1) {
      const void* hit = std::memchr(data + i, b0, n - i);
      if (!hit) break;
      i = static_cast<size_t>(static_cast<const char*>(hit) - data);
    } else {
      while (i < n && added_root_next_[static_cast<uint8_t>(data[i])] < 0) ++i;
      if (i >= n) break;
    }
    int32_t cur = added_root_next_[static_cast<uint8_t>(data[i])];
    size_t best_len = 0;
    int32_t best_tok = -1;
    size_t j = i + 1;
    if (added_trie_[cur].token_idx >= 0) {
      best_len = 1;
      best_tok = added_tokens_[added_trie_[cur].token_idx].id;
    }
    while (j < n) {
      const uint8_t ch = static_cast<uint8_t>(data[j]);
      int32_t nxt = -1;
      for (const auto& kv : added_trie_[cur].next) {
        if (kv.first == ch) { nxt = kv.second; break; }
      }
      if (nxt < 0) break;
      cur = nxt;
      ++j;
      if (added_trie_[cur].token_idx >= 0) {
        best_len = j - i;
        best_tok = added_tokens_[added_trie_[cur].token_idx].id;
      }
    }
    if (best_len > 0) {
      spans.emplace_back(i, i + best_len);
      ids.push_back(best_tok);
      i += best_len;
    } else {
      ++i;
    }
  }
}

namespace {

struct alignas(64) WordCacheSlot {
  uint64_t gen = 0;
  int32_t toks[6]{};
  char key[24]{};
  uint8_t len = 0;
  uint8_t n_toks = 0;
  uint8_t pad[6]{};
};
static_assert(sizeof(WordCacheSlot) == 64, "WordCacheSlot must be 64 bytes");

constexpr size_t kWordCacheBits = 14;
constexpr size_t kWordCacheSize = 1u << kWordCacheBits;  // 16384 * 64B = 1 MiB per thread
constexpr size_t kWordCacheMask = kWordCacheSize - 1;

inline uint64_t hash_seg(const char* p, size_t n) {
  uint64_t h = 0xCBF29CE484222325ULL ^ (n * 0x9E3779B97F4A7C15ULL);
  while (n >= 8) {
    uint64_t v;
    std::memcpy(&v, p, 8);
    h = (h ^ v) * 0x100000001B3ULL;
    p += 8;
    n -= 8;
  }
  uint64_t tail = 0;
  if (n > 0) std::memcpy(&tail, p, n);
  h = (h ^ tail) * 0x100000001B3ULL;
  return h ^ (h >> 32);
}

struct HeapItem {
  int32_t rank;
  int32_t pos;
  uint32_t ver_l;
  uint32_t ver_r;
};

inline bool heap_less(const HeapItem& a, const HeapItem& b) {
  if (a.rank != b.rank) return a.rank < b.rank;
  return a.pos < b.pos;
}

struct BpeScratch {
  std::vector<int32_t> tok;
  std::vector<int32_t> prev;
  std::vector<int32_t> next;
  std::vector<uint8_t> alive;
  std::vector<uint32_t> ver;
  std::vector<uint32_t> stamp;
  std::vector<HeapItem> heap;
  std::vector<int32_t> touched;
  std::vector<int32_t> deferred;
  uint32_t round_id = 1;

  inline void heap_push(const HeapItem& item) {
    heap.push_back(item);
    size_t i = heap.size() - 1;
    while (i > 0) {
      size_t p = (i - 1) >> 1;
      if (!heap_less(heap[i], heap[p])) break;
      HeapItem tmp = heap[i];
      heap[i] = heap[p];
      heap[p] = tmp;
      i = p;
    }
  }

  inline HeapItem heap_pop() {
    HeapItem top = heap[0];
    HeapItem last = heap.back();
    heap.pop_back();
    if (!heap.empty()) {
      const size_t n = heap.size();
      size_t i = 0;
      for (;;) {
        size_t l = (i << 1) + 1;
        if (l >= n) break;
        size_t r = l + 1;
        size_t best = (r < n && heap_less(heap[r], heap[l])) ? r : l;
        if (!heap_less(heap[best], last)) break;
        heap[i] = heap[best];
        i = best;
      }
      heap[i] = last;
    }
    return top;
  }
};

inline bool is_safe_chunk_split(unsigned char a, unsigned char b) {
  if ((a == '\n' || a == '\r') && b != '\n' && b != '\r' && (b & 0xC0) != 0x80) return true;
  if (is_ascii_alpha(a) && b < 0x80 && !is_ascii_alpha(b)) return true;
  if (a >= '0' && a <= '9' && b < 0x80 && !(b >= '0' && b <= '9')) return true;
  return false;
}

}  // namespace

void Dsv41Tokenizer::encode_bpe_segment(std::string_view seg, std::vector<int32_t>& out) const {
  const size_t slen = seg.size();
  if (slen == 0) return;

  if (slen == 1) {
    const int32_t id = byte_to_tok_id_[static_cast<unsigned char>(seg[0])];
    if (id >= 0) out.push_back(id);
    return;
  }

  WordCacheSlot* wslot = nullptr;
  if (slen <= 24) {
    thread_local std::vector<WordCacheSlot> tl_cache(kWordCacheSize);
    const uint64_t h = hash_seg(seg.data(), slen);
    wslot = &tl_cache[static_cast<size_t>(h & kWordCacheMask)];
    if (wslot->gen == cache_gen_ && wslot->len == slen &&
        std::memcmp(wslot->key, seg.data(), slen) == 0) {
      out.insert(out.end(), wslot->toks, wslot->toks + wslot->n_toks);
      return;
    }
  }

  if (slen <= 32) {
    int32_t word[32];
    size_t len = 0;
    for (size_t i = 0; i < slen; ++i) {
      const int32_t id = byte_to_tok_id_[static_cast<unsigned char>(seg[i])];
      if (id >= 0) word[len++] = id;
    }
    if (len == 2) {
      if (const MergeSlot* m = find_merge(word[0], word[1])) {
        word[0] = m->merged_id;
        len = 1;
      }
    } else if (len > 2) {
      constexpr int32_t kNoMerge = std::numeric_limits<int32_t>::max();
      int32_t prank[32];
      int32_t pmerged[32];
      for (size_t i = 0; i + 1 < len; ++i) {
        if (const MergeSlot* m = find_merge(word[i], word[i + 1])) {
          prank[i] = m->rank;
          pmerged[i] = m->merged_id;
        } else {
          prank[i] = kNoMerge;
          pmerged[i] = -1;
        }
      }
      while (len > 1) {
        int32_t best_rank = kNoMerge;
        size_t best_pos = 0;
        for (size_t i = 0; i + 1 < len; ++i) {
          if (prank[i] < best_rank) {
            best_rank = prank[i];
            best_pos = i;
          }
        }
        if (best_rank == kNoMerge) break;
        const int32_t pair_l = word[best_pos];
        const int32_t pair_r = word[best_pos + 1];
        const int32_t best_merged = pmerged[best_pos];
        uint8_t dirty[32];
        size_t w = 0;
        for (size_t r = 0; r < len; ) {
          if (r + 1 < len && word[r] == pair_l && word[r + 1] == pair_r) {
            word[w] = best_merged;
            dirty[w] = 1;
            ++w;
            r += 2;
          } else {
            word[w] = word[r];
            dirty[w] = 0;
            if (r + 1 < len && w != r) {
              prank[w] = prank[r];
              pmerged[w] = pmerged[r];
            }
            ++w;
            ++r;
          }
        }
        len = w;
        for (size_t i = 0; i + 1 < len; ++i) {
          if (dirty[i] | dirty[i + 1]) {
            if (const MergeSlot* m = find_merge(word[i], word[i + 1])) {
              prank[i] = m->rank;
              pmerged[i] = m->merged_id;
            } else {
              prank[i] = kNoMerge;
              pmerged[i] = -1;
            }
          }
        }
      }
    }
    out.insert(out.end(), word, word + len);
    if (wslot && len <= 6) {
      wslot->gen = cache_gen_;
      wslot->len = static_cast<uint8_t>(slen);
      wslot->n_toks = static_cast<uint8_t>(len);
      std::memcpy(wslot->key, seg.data(), slen);
      if (len > 0) std::memcpy(wslot->toks, word, len * sizeof(int32_t));
    }
    return;
  }

  // Long segment (L > 32): exact batch-rank doubly-linked list + binary min-heap (O(L log L)).
  thread_local BpeScratch sc;
  auto& tok = sc.tok;
  auto& prev = sc.prev;
  auto& next = sc.next;
  auto& alive = sc.alive;
  auto& ver = sc.ver;
  auto& stamp = sc.stamp;
  auto& heap = sc.heap;
  auto& touched = sc.touched;

  tok.clear();
  if (tok.capacity() < slen) tok.reserve(slen);
  for (size_t i = 0; i < slen; ++i) {
    const int32_t id = byte_to_tok_id_[static_cast<unsigned char>(seg[i])];
    if (id >= 0) tok.push_back(id);
  }
  const int32_t L = static_cast<int32_t>(tok.size());
  if (L <= 1) {
    if (L == 1) out.push_back(tok[0]);
    return;
  }

  prev.resize(static_cast<size_t>(L));
  next.resize(static_cast<size_t>(L));
  alive.assign(static_cast<size_t>(L), 1);
  ver.assign(static_cast<size_t>(L), 0);
  if (stamp.size() < static_cast<size_t>(L)) stamp.assign(static_cast<size_t>(L), 0);
  heap.clear();
  if (heap.capacity() < static_cast<size_t>(L)) heap.reserve(static_cast<size_t>(L));
  touched.clear();

  for (int32_t i = 0; i < L; ++i) {
    prev[i] = i - 1;
    next[i] = (i + 1 < L) ? (i + 1) : -1;
  }
  for (int32_t i = 0; i + 1 < L; ++i) {
    if (const MergeSlot* m = find_merge(tok[i], tok[i + 1])) {
      sc.heap_push({m->rank, i, 0u, 0u});
    }
  }

  while (!heap.empty()) {
    HeapItem first = sc.heap_pop();
    const int32_t fp = first.pos;
    const int32_t fr = next[fp];
    if (!alive[fp] || fr < 0 || !alive[fr] || ver[fp] != first.ver_l || ver[fr] != first.ver_r) {
      continue;
    }
    const int32_t cur_rank = first.rank;
    const MergeSlot* fm = find_merge(tok[fp], tok[fr]);
    if (!fm || fm->rank != cur_rank) continue;

    const int32_t pair_l = tok[fp];
    const int32_t pair_r = tok[fr];
    const int32_t merged_id = fm->merged_id;

    touched.clear();
    {
      const int32_t nr = next[fr];
      tok[fp] = merged_id;
      alive[fr] = 0;
      ++ver[fp];
      next[fp] = nr;
      if (nr >= 0) prev[nr] = fp;
      touched.push_back(fp);
    }

    sc.deferred.clear();
    while (!heap.empty() && heap[0].rank == cur_rank) {
      HeapItem e = sc.heap_pop();
      const int32_t p = e.pos;
      const int32_t r = next[p];
      if (!alive[p] || r < 0 || !alive[r] || ver[p] != e.ver_l || ver[r] != e.ver_r) {
        continue;
      }
      if (tok[p] == pair_l && tok[r] == pair_r) {
        const int32_t nr = next[r];
        tok[p] = merged_id;
        alive[r] = 0;
        ++ver[p];
        next[p] = nr;
        if (nr >= 0) prev[nr] = p;
        touched.push_back(p);
      } else {
        sc.deferred.push_back(p);
      }
    }

    uint32_t rid = ++sc.round_id;
    if (rid == 0) {
      std::fill(stamp.begin(), stamp.end(), 0u);
      rid = sc.round_id = 1;
    }
    for (int32_t p : touched) {
      const int32_t pv = prev[p];
      if (pv >= 0 && stamp[pv] != rid) {
        stamp[pv] = rid;
        if (const MergeSlot* m = find_merge(tok[pv], tok[p])) {
          sc.heap_push({m->rank, pv, ver[pv], ver[p]});
        }
      }
      const int32_t nx = next[p];
      if (nx >= 0 && stamp[p] != rid) {
        stamp[p] = rid;
        if (const MergeSlot* m = find_merge(tok[p], tok[nx])) {
          sc.heap_push({m->rank, p, ver[p], ver[nx]});
        }
      }
    }
    for (int32_t p : sc.deferred) {
      const int32_t nx = next[p];
      if (alive[p] && nx >= 0 && alive[nx] && stamp[p] != rid) {
        stamp[p] = rid;
        if (const MergeSlot* m = find_merge(tok[p], tok[nx])) {
          sc.heap_push({m->rank, p, ver[p], ver[nx]});
        }
      }
    }
  }

  for (int32_t p = 0; p >= 0; p = next[p]) {
    out.push_back(tok[p]);
  }
}

void Dsv41Tokenizer::pretokenize_and_encode(std::string_view text, std::vector<int32_t>& out) const {
  if (text.empty()) return;
  thread_local std::vector<CpSpan> tl_cps;

  auto encode_chunk = [&](std::string_view chunk) {
    decode_cps(chunk, tl_cps);
    const size_t n = tl_cps.size() - 1;  // exclude sentinel

    auto run_split2 = [&](size_t lo, size_t hi) {
      size_t i = lo;
      while (i < hi) {
        const bool is_ck = is_cjk_kana(tl_cps[i].cp);
        size_t j = i + 1;
        while (j < hi && is_cjk_kana(tl_cps[j].cp) == is_ck) ++j;
        split_regex3(tl_cps, i, j, [&](size_t bs, size_t be) {
          encode_bpe_segment(chunk.substr(bs, be - bs), out);
        });
        i = j;
      }
    };

    size_t i = 0, non_num_start = 0;
    while (i < n) {
      if (is_uni_N(tl_cps[i].cp)) {
        if (i > non_num_start) run_split2(non_num_start, i);
        size_t j = i;
        while (j < n && (j - i) < 3 && is_uni_N(tl_cps[j].cp)) ++j;
        split_regex3(tl_cps, i, j, [&](size_t bs, size_t be) {
          encode_bpe_segment(chunk.substr(bs, be - bs), out);
        });
        i = j;
        non_num_start = j;
      } else {
        ++i;
      }
    }
    if (n > non_num_start) run_split2(non_num_start, n);
  };

  constexpr size_t kChunkTarget = 65536;
  const size_t total = text.size();
  if (total <= kChunkTarget) {
    encode_chunk(text);
    return;
  }

  size_t off = 0;
  while (off < total) {
    if (total - off <= kChunkTarget) {
      encode_chunk(text.substr(off));
      break;
    }
    size_t split = off + kChunkTarget;
    while (split < total &&
           !is_safe_chunk_split(static_cast<unsigned char>(text[split - 1]),
                                static_cast<unsigned char>(text[split]))) {
      ++split;
    }
    encode_chunk(text.substr(off, split - off));
    off = split;
  }
}

std::vector<int32_t> Dsv41Tokenizer::encode(std::string_view text, bool add_bos, bool parse_special) const {
  std::vector<int32_t> out;
  out.reserve((add_bos ? 1 : 0) + text.size() / 3 + 16);
  if (add_bos) out.push_back(bos_id_);
  if (text.empty()) return out;
  if (!parse_special) {
    pretokenize_and_encode(text, out);
    return out;
  }
  thread_local std::vector<std::pair<size_t, size_t>> tl_spans;
  thread_local std::vector<int32_t> tl_ids;
  match_added_tokens(text, tl_spans, tl_ids);
  size_t cursor = 0;
  for (size_t k = 0; k < tl_spans.size(); ++k) {
    if (tl_spans[k].first > cursor) {
      pretokenize_and_encode(text.substr(cursor, tl_spans[k].first - cursor), out);
    }
    out.push_back(tl_ids[k]);
    cursor = tl_spans[k].second;
  }
  if (cursor < text.size()) pretokenize_and_encode(text.substr(cursor), out);
  return out;
}

std::string Dsv41Tokenizer::decode_token_bytes(int32_t id, bool skip_special_tokens) const {
  const size_t n = id_to_tok_.size();
  if (id < 0 || static_cast<size_t>(id) >= n) return {};
  if (skip_special_tokens && id_is_special_[id]) return {};
  const std::string* td = id_to_tok_.data();
  const uint8_t* sd = id_is_special_.data();
  auto& store = decoded_cache_store();
  {
    std::shared_lock<std::shared_mutex> lk(store.mu);
    auto it = store.by_tok.find(this);
    if (it != store.by_tok.end() && it->second &&
        it->second->vocab_size == n &&
        it->second->tok_data == td &&
        it->second->spec_data == sd) {
      return it->second->bytes[static_cast<size_t>(id)];
    }
  }
  auto cache = build_decoded_token_cache(id_to_tok_, id_is_special_, cp_to_byte_);
  std::string out = cache->bytes[static_cast<size_t>(id)];
  install_decoded_cache(this, std::move(cache));
  return out;
}

std::string Dsv41Tokenizer::decode(const std::vector<int32_t>& ids, bool skip_special_tokens) const {
  std::string out;
  out.reserve(ids.size() * 4);
  if (ids.empty() || id_to_tok_.empty()) return out;
  const size_t n = id_to_tok_.size();
  auto cache = get_or_build_decoded_cache(this, id_to_tok_, id_is_special_, cp_to_byte_);
  for (int32_t id : ids) {
    if (id < 0 || static_cast<size_t>(id) >= n) continue;
    if (skip_special_tokens && id_is_special_[id]) continue;
    out += cache->bytes[static_cast<size_t>(id)];
  }
  return out;
}

std::string Dsv41Tokenizer::render_chat(const std::vector<ChatMessage>& raw_messages,
                                        const Json& tools,
                                        const ChatRenderOptions& opts) const {
  return render_chat_impl(&raw_messages, nullptr, tools, opts, nullptr);
}

std::string Dsv41Tokenizer::render_chat_impl(
    const std::vector<ChatMessage>* raw_ref,
    std::vector<ChatMessage>* raw_owned,
    const Json& tools,
    const ChatRenderOptions& opts,
    std::vector<std::pair<std::string, bool>>* out_segs) const {
  const size_t n_raw = raw_owned ? raw_owned->size() : raw_ref->size();
  std::vector<ChatMessage> mlist;
  mlist.reserve(n_raw + 1);
  for (size_t ri = 0; ri < n_raw; ++ri) {
    ChatMessage local_copy;
    ChatMessage& msg = raw_owned ? (*raw_owned)[ri] : (local_copy = (*raw_ref)[ri]);
    if (msg.role == "developer") msg.role = "system";
    if (msg.role == "tool") {
      Json tblock = Json::make_object();
      tblock.set("type", Json::make_string("tool_result"));
      tblock.set("tool_use_id", raw_owned ? Json::make_string(std::move(msg.tool_call_id))
                                          : Json::make_string(msg.tool_call_id));
      if (msg.has_content_blocks && msg.content_blocks.is_array()) {
        tblock.set("content", raw_owned ? std::move(msg.content_blocks) : msg.content_blocks);
      } else {
        tblock.set("content", raw_owned ? Json::make_string(std::move(msg.content))
                                        : Json::make_string(msg.content));
      }
      if (const Json* ie = msg.response_format.find("is_error"); ie && ie->as_bool(false)) {
        tblock.set("is_error", Json::make_bool(true));
      }
      if (!mlist.empty() && mlist.back().role == "user") {
        mlist.back().content_blocks.push(std::move(tblock));
      } else {
        ChatMessage u;
        u.role = "user";
        u.has_content_blocks = true;
        u.content_blocks = Json::make_array();
        u.content_blocks.push(std::move(tblock));
        mlist.push_back(std::move(u));
      }
    } else if (msg.role == "user") {
      Json blocks = Json::make_array();
      if (msg.has_content_blocks && msg.content_blocks.is_array()) {
        blocks = raw_owned ? std::move(msg.content_blocks) : msg.content_blocks;
      } else {
        Json tb = Json::make_object();
        tb.set("type", Json::make_string("text"));
        tb.set("text", raw_owned ? Json::make_string(std::move(msg.content))
                                 : Json::make_string(msg.content));
        blocks.push(std::move(tb));
      }
      if (!mlist.empty() && mlist.back().role == "user" && mlist.back().task.empty()) {
        for (auto& b : blocks.arr) mlist.back().content_blocks.push(std::move(b));
      } else {
        ChatMessage u = raw_owned ? std::move(msg) : msg;
        u.has_content_blocks = true;
        u.content_blocks = std::move(blocks);
        mlist.push_back(std::move(u));
      }
    } else {
      mlist.push_back(raw_owned ? std::move(msg) : msg);
    }
  }

  if (tools.is_array() && !tools.arr.empty()) {
    if (!mlist.empty() && mlist[0].role == "system") {
      if (!mlist[0].tools.is_array() || mlist[0].tools.arr.empty()) mlist[0].tools = tools;
    } else {
      ChatMessage sys;
      sys.role = "system";
      sys.tools = tools;
      mlist.insert(mlist.begin(), std::move(sys));
    }
  }

  std::vector<std::string> last_tc_ids;
  for (auto& m : mlist) {
    if (m.role == "assistant" && !m.tool_calls.empty()) {
      last_tc_ids.clear();
      for (const auto& tc : m.tool_calls) last_tc_ids.push_back(tc.id);
    } else if (m.role == "user" && m.content_blocks.is_array()) {
      std::vector<std::pair<int, Json>> tblocks;
      for (size_t i = 0; i < m.content_blocks.arr.size(); ++i) {
        const Json& b = m.content_blocks.arr[i];
        const Json* ty = b.find("type");
        if (ty && ty->is_string() && ty->s == "tool_result") {
          int order = 0;
          std::string tuid;
          if (const Json* u = b.find("tool_use_id"); u && u->is_string()) tuid = u->s;
          for (size_t k = 0; k < last_tc_ids.size(); ++k) {
            if (!last_tc_ids[k].empty() && last_tc_ids[k] == tuid) order = static_cast<int>(k);
          }
          tblocks.emplace_back(order, b);
        }
      }
      if (tblocks.size() > 1) {
        std::stable_sort(tblocks.begin(), tblocks.end(),
                         [](const auto& a, const auto& b) { return a.first < b.first; });
        size_t ti = 0;
        for (auto& b : m.content_blocks.arr) {
          const Json* ty = b.find("type");
          if (ty && ty->is_string() && ty->s == "tool_result") b = std::move(tblocks[ti++].second);
        }
      }
    }
  }

  int last_user = -1;
  bool has_tools = false;
  for (size_t idx = 0; idx < mlist.size(); ++idx) {
    const auto& m = mlist[idx];
    bool starts_turn = (m.role == "system" && idx > 0);
    if (m.role == "user") {
      bool found = !m.content_blocks.is_array() || m.content_blocks.arr.empty();
      if (m.content_blocks.is_array()) {
        for (const auto& b : m.content_blocks.arr) {
          const Json* ty = b.find("type");
          if (ty && ty->is_string() && (ty->s == "text" || ty->s == "image" || ty->s == "image_url")) {
            found = true;
          }
        }
      }
      starts_turn = found;
    }
    if (starts_turn) last_user = static_cast<int>(idx);
    if (m.tools.is_array() && !m.tools.arr.empty()) has_tools = true;
  }

  const bool thinking = opts.resolved_thinking();
  const int budget = opts.resolved_budget();
  const bool effective_drop = opts.drop_thinking && !has_tools;

  std::string out;
  auto emit_ctrl = [&](std::string_view s) {
    if (out_segs) {
      if (out_segs->empty() || !out_segs->back().second) out_segs->emplace_back(std::string(s), true);
      else out_segs->back().first.append(s.data(), s.size());
    } else {
      out.append(s.data(), s.size());
    }
  };
  auto emit_text = [&](std::string_view s) {
    if (s.empty()) return;
    if (out_segs) {
      if (out_segs->empty() || out_segs->back().second) out_segs->emplace_back(std::string(s), false);
      else out_segs->back().first.append(s.data(), s.size());
    } else {
      out.append(s.data(), s.size());
    }
  };

  emit_ctrl("<｜begin▁of▁sentence｜>");
  for (size_t idx = 0; idx < mlist.size(); ++idx) {
    const auto& m = mlist[idx];
    std::string content = m.content;
    if (m.role != "user" && content.empty() && m.has_content_blocks && m.content_blocks.is_array()) {
      content = joined_text_blocks(m.content_blocks);
    }

    if (idx == 0) {
      if (thinking || m.role == "system") emit_ctrl("<｜System｜>");
      if (thinking) {
        emit_text("Reasoning Effort: " + std::to_string(budget) +
                  " (range 1-100, the higher the value, the more thorough the reasoning)\n\n");
      }
    }

    if (m.role == "system") {
      if (idx > 0) emit_ctrl("<｜System｜>");
      emit_text(content);
      if (m.tools.is_array() && !m.tools.arr.empty()) emit_text("\n\n" + render_tools_block(m.tools));
      if (!m.response_format.is_null() && m.response_format.is_object()) {
        emit_text("\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n");
        emit_text(json_dump(m.response_format, /*spaced=*/true));
      }
    } else if (m.role == "user") {
      emit_ctrl("<｜User｜>");
      bool first = true;
      if (m.content_blocks.is_array()) {
        for (const auto& b : m.content_blocks.arr) {
          if (!first) emit_text("\n\n");
          first = false;
          const Json* ty = b.find("type");
          std::string t = (ty && ty->is_string()) ? ty->s : "";
          if (t == "text" || t == "input_text") {
            if (const Json* tx = b.find("text"); tx && tx->is_string()) emit_text(tx->s);
          } else if (t == "image" || t == "image_url") {
            emit_ctrl(kImgTok);
          } else if (t == "tool_result") {
            const Json* ie = b.find("is_error");
            const bool is_err = ie && ie->as_bool(false);
            emit_text(is_err ? "<tool_result is_error=\"true\">" : "<tool_result>");
            const Json* tc = b.find("content");
            if (tc && tc->is_array()) {
              bool first_tr = true;
              for (const Json& tb : tc->arr) {
                if (!tb.is_object()) continue;
                const Json* tty = tb.find("type");
                if (!tty || !tty->is_string()) continue;
                if (tty->s == "text" || tty->s == "input_text") {
                  if (!first_tr) emit_text("\n\n");
                  first_tr = false;
                  if (const Json* tx = tb.find("text"); tx && tx->is_string()) emit_text(tx->s);
                } else if (tty->s == "image" || tty->s == "image_url") {
                  if (!first_tr) emit_text("\n\n");
                  first_tr = false;
                  emit_ctrl(kImgTok);
                }
              }
            } else if (tc && tc->is_string()) emit_text(tc->s);
            else if (tc && !tc->is_null()) emit_text(json_dump(*tc, /*spaced=*/false));
            emit_text("</tool_result>");
          } else if (!t.empty()) {
            emit_text("[Unsupported " + t + "]");
          }
        }
      }
    } else if (m.role == "latest_reminder") {
      emit_ctrl("<｜latest_reminder｜>");
      emit_text(content);
    } else if (m.role == "assistant") {
      bool prev_has_task = (idx > 0 && !mlist[idx - 1].task.empty());
      if (thinking && !prev_has_task && (!effective_drop || static_cast<int>(idx) > last_user)) {
        emit_text(m.reasoning_content);
        emit_ctrl("</think>");
      }
      emit_text(content);
      if (!m.tool_calls.empty()) {
        emit_ctrl("\n\n<");
        emit_ctrl(kDsmlMarker);
        emit_ctrl(" calls>\n");
        for (size_t ti = 0; ti < m.tool_calls.size(); ++ti) {
          if (ti > 0) emit_text("\n");
          const auto& tc = m.tool_calls[ti];
          std::string qname = qualified_tool_name(tc.name, tc.ns);
          emit_ctrl("<");
          emit_ctrl(kDsmlMarker);
          emit_ctrl(" invoke name=\"");
          emit_text(qname);
          emit_ctrl("\">\n");
          Json args = tc.arguments;
          if (!args.is_object()) {
            Json wrapped = Json::make_object();
            wrapped.set("arguments", std::move(args));
            args = std::move(wrapped);
          }
          for (size_t pi = 0; pi < args.obj.size(); ++pi) {
            if (pi > 0) emit_text("\n");
            const auto& kv = args.obj[pi];
            bool is_str = kv.second.is_string();
            emit_ctrl("<");
            emit_ctrl(kDsmlMarker);
            emit_ctrl(" parameter name=\"");
            emit_text(kv.first);
            emit_ctrl(is_str ? "\" string=\"true\">" : "\" string=\"false\">");
            emit_text(is_str ? kv.second.s : json_dump(kv.second, /*spaced=*/true));
            emit_ctrl("</");
            emit_ctrl(kDsmlMarker);
            emit_ctrl(" parameter>");
          }
          emit_ctrl("\n</");
          emit_ctrl(kDsmlMarker);
          emit_ctrl(" invoke>");
        }
        emit_ctrl("\n</");
        emit_ctrl(kDsmlMarker);
        emit_ctrl(" calls>");
      }
      if (!m.wo_eos) emit_ctrl("<｜end▁of▁sentence｜>");
    }

    bool is_last = (idx + 1 == mlist.size());
    bool next_is_asst = !is_last &&
                        (mlist[idx + 1].role == "assistant" || mlist[idx + 1].role == "latest_reminder");
    if (is_last || next_is_asst) {
      if (!m.task.empty()) {
        if (m.task == "action") {
          emit_ctrl("<｜Assistant｜>");
          emit_ctrl(thinking ? "<think>" : "</think>");
          emit_ctrl("<｜action｜>");
        } else if (m.task == "query") emit_ctrl("<｜query｜>");
        else if (m.task == "authority") emit_ctrl("<｜authority｜>");
        else if (m.task == "domain") emit_ctrl("<｜domain｜>");
        else if (m.task == "title") emit_ctrl("<｜title｜>");
        else if (m.task == "read_url") emit_ctrl("<｜read_url｜>");
      } else if ((m.role == "user" || (m.role == "system" && idx > 0)) &&
                 (opts.add_generation_prompt || !is_last)) {
        emit_ctrl("<｜Assistant｜>");
        bool emit_think = thinking && (!effective_drop || static_cast<int>(idx) >= last_user);
        emit_ctrl(emit_think ? "<think>" : "</think>");
      }
    }
  }
  return out;
}

void Dsv41Tokenizer::parse_json_messages(const Json& messages_json,
                                         std::vector<ChatMessage>& msgs) {
  if (!messages_json.is_array()) return;
  msgs.reserve(messages_json.arr.size());
  for (const Json& mj : messages_json.arr) {
    if (!mj.is_object()) continue;
    ChatMessage m;
    if (const Json* r = mj.find("role"); r && r->is_string()) m.role = r->s;
    if (const Json* c = mj.find("content")) {
      if (c->is_string()) m.content = c->s;
      else if (c->is_array()) { m.has_content_blocks = true; m.content_blocks = *c; }
      else if (!c->is_null()) m.content = json_dump(*c, /*spaced=*/false);
    }
    if (const Json* cb = mj.find("content_blocks"); cb && cb->is_array()) {
      if (m.role == "user" || (m.role == "tool" && m.content.empty()) || !m.has_content_blocks) {
        m.has_content_blocks = true;
        m.content_blocks = *cb;
      }
    }
    if (const Json* rf = mj.find("response_format"); rf && rf->is_object()) m.response_format = *rf;
    if (m.role == "tool") {
      if (const Json* ie = mj.find("is_error"); ie && ie->as_bool(false)) {
        if (!m.response_format.is_object()) m.response_format = Json::make_object();
        m.response_format.set("is_error", Json::make_bool(true));
      }
    }
    if (const Json* rc = mj.find("reasoning_content"); rc && rc->is_string()) m.reasoning_content = rc->s;
    else if (const Json* th = mj.find("thinking"); th && th->is_string()) m.reasoning_content = th->s;
    if (const Json* tci = mj.find("tool_call_id"); tci && tci->is_string()) m.tool_call_id = tci->s;
    if (const Json* tsk = mj.find("task"); tsk && tsk->is_string()) m.task = tsk->s;
    if (const Json* we = mj.find("wo_eos")) m.wo_eos = we->as_bool(false);
    if (const Json* mt = mj.find("tools"); mt && mt->is_array()) m.tools = *mt;
    if (const Json* tcs = mj.find("tool_calls"); tcs && tcs->is_array()) {
      for (const Json& tcj : tcs->arr) {
        if (!tcj.is_object()) continue;
        ChatToolCall tc;
        if (const Json* id = tcj.find("id"); id && id->is_string()) tc.id = id->s;
        const Json* fn = tcj.find("function");
        if (fn && fn->is_object()) {
          if (const Json* nm = fn->find("name"); nm && nm->is_string()) tc.name = nm->s;
          if (const Json* ns = tcj.find("namespace"); ns && ns->is_string()) tc.ns = ns->s;
          else if (const Json* fns = fn->find("namespace"); fns && fns->is_string()) tc.ns = fns->s;
          if (const Json* ar = fn->find("arguments")) {
            if (ar->is_string()) {
              Json parsed;
              if (json_parse(ar->s, parsed) && parsed.is_object()) tc.arguments = std::move(parsed);
              else tc.arguments = Json::make_object();
            } else {
              tc.arguments = *ar;
            }
          }
        }
        m.tool_calls.push_back(std::move(tc));
      }
    }
    msgs.push_back(std::move(m));
  }
}

std::string Dsv41Tokenizer::render_chat_json(const Json& messages_json,
                                             const Json& tools_json,
                                             const ChatRenderOptions& opts) const {
  std::vector<ChatMessage> msgs;
  parse_json_messages(messages_json, msgs);
  return render_chat_impl(nullptr, &msgs, tools_json, opts, nullptr);
}

std::vector<int32_t> Dsv41Tokenizer::encode_chat_json(const Json& messages_json,
                                                      const Json& tools_json,
                                                      const ChatRenderOptions& opts) const {
  std::vector<ChatMessage> msgs;
  parse_json_messages(messages_json, msgs);
  std::vector<std::pair<std::string, bool>> segs;
  (void)render_chat_impl(nullptr, &msgs, tools_json, opts, &segs);
  std::vector<int32_t> out;
  size_t total_bytes = 0;
  for (const auto& s : segs) total_bytes += s.first.size();
  out.reserve(total_bytes / 3 + 16);
  for (const auto& s : segs) {
    auto chunk = encode(s.first, /*add_bos=*/false, /*parse_special=*/s.second);
    out.insert(out.end(), chunk.begin(), chunk.end());
  }
  return out;
}

std::vector<DsmlToolSpec> Dsv41Tokenizer::build_dsml_tool_specs(const Json& tools_json) const {
  std::vector<DsmlToolSpec> out;
  if (!tools_json.is_array()) return out;
  for (const Json& tool : tools_json.arr) {
    const Json* fn = tool.find("function");
    if (!fn || !fn->is_object()) fn = &tool;
    const Json* nm = fn->find("name");
    if (!nm || !nm->is_string()) continue;
    std::string ns_name;
    if (const Json* ns_j = tool.find("namespace")) {
      if (ns_j->is_string()) ns_name = ns_j->s;
      else if (ns_j->is_object()) {
        if (const Json* nn = ns_j->find("name"); nn && nn->is_string()) ns_name = nn->s;
      }
    }
    if (ns_name.empty()) {
      if (const Json* ns_j = fn->find("namespace")) {
        if (ns_j->is_string()) ns_name = ns_j->s;
        else if (ns_j->is_object()) {
          if (const Json* nn = ns_j->find("name"); nn && nn->is_string()) ns_name = nn->s;
        }
      }
    }
    DsmlToolSpec spec;
    spec.name_toks = encode(qualified_tool_name(nm->s, ns_name), false, false);
    const Json* params = fn->find("parameters");
    if (!params) params = fn->find("input_schema");
    if (params && params->is_object()) {
      std::vector<std::string> req_names;
      if (const Json* req = params->find("required"); req && req->is_array()) {
        for (const Json& r : req->arr) if (r.is_string()) req_names.push_back(r.s);
      }
      if (const Json* props = params->find("properties"); props && props->is_object()) {
        for (const auto& kv : props->obj) {
          DsmlParamSpec ps;
          ps.name_toks = encode(kv.first, false);
          ps.is_string = true;
          if (const Json* ty = kv.second.find("type")) {
            if (ty->is_string()) {
              ps.is_string = (ty->s == "string");
            } else if (ty->is_array()) {
              bool has_str = false, has_other = false;
              for (const Json& el : ty->arr) {
                if (!el.is_string()) { has_other = true; continue; }
                if (el.s == "string") has_str = true;
                else if (el.s != "null") has_other = true;
              }
              ps.is_string = (has_str && !has_other);
            }
          }
          ps.required = (std::find(req_names.begin(), req_names.end(), kv.first) != req_names.end());
          spec.params.push_back(std::move(ps));
        }
      }
    }
    out.push_back(std::move(spec));
  }
  return out;
}

}  // namespace dsv41
