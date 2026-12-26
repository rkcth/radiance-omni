/* fleet/plugin_options.cpp -- checking a file's plugin-options before anything is loaded
 * (fleet/fleet.h, plugin/options.h).
 */
#include "fleet/fleet.h"
#include "build/startup.h"
#include "plugin/options.h"

#include <map>
#include <mutex>
#include <utility>

namespace rad::fleet {

namespace {
using ScanKey = std::pair<std::string, std::vector<std::string>>;
std::mutex g_scan_cache_mu;
std::map<ScanKey, std::vector<PluginOptionSchema>> g_scan_cache;
}  // namespace

int check_plugin_options(const FleetConfig& fc, bool print, bool use_cache, bool allow_dlopen) {
    bool any = false;
    for (const ModelEntry& m : fc.models) any |= !m.cfg.plugin_options.empty();
    if (!any) return RAD_OK;

    /* Key by exact (radiance_home, kernel_hierarchy) tuple to avoid delimiter collisions. When
     * use_cache is true (live Fleet::reload()), reuse startup-scanned schemas so live GPU/AQL
     * serving never calls dlopen()/dlclose() on plugin libraries mid-flight. When allow_dlopen is
     * false (HTTP dry-run validation), validate strictly against the mutex-protected scan cache
     * without calling dlopen() or touching unsynchronized process registries. */
    std::map<ScanKey, std::vector<PluginOptionSchema>> scanned;
    for (const ModelEntry& m : fc.models) {
        const Config& c = m.cfg;
        if (c.plugin_options.empty()) continue;
        const ScanKey key{ c.radiance_home, c.kernel_hierarchy };
        auto at = scanned.find(key);
        if (at == scanned.end()) {
            std::vector<PluginOptionSchema> declared;
            bool hit = false;
            if (use_cache || !allow_dlopen) {
                std::lock_guard<std::mutex> lk(g_scan_cache_mu);
                auto ci = g_scan_cache.find(key);
                if (ci != g_scan_cache.end()) {
                    declared = ci->second;
                    hit = true;
                }
            }
            if (!hit) {
                if (!allow_dlopen) {
                    RAD_ERR("%s: adding plugin-options on a running fleet without a startup scan "
                            "needs a restart", fc.path.c_str());
                    return RAD_E_STATE;
                }
                if (int s = rad_tools_scan_plugin_options(c.radiance_home, c.kernel_hierarchy,
                                                          &declared);
                    s < 0) {
                    RAD_ERR("%s: the plugins under %s could not be read to check plugin-options "
                            "(above)", fc.path.c_str(), c.radiance_home.c_str());
                    return RAD_E_INVAL;
                }
                std::lock_guard<std::mutex> lk(g_scan_cache_mu);
                g_scan_cache[key] = declared;
            }
            at = scanned.emplace(key, std::move(declared)).first;
        }
        ResolvedPluginOptions r;
        if (int s = resolve_plugin_options(at->second, c.plugin_options, &r); s < 0) return s;
        if (!print) continue;
        for (const std::string& l : describe_plugin_options(r))
            RAD_INFO("%s: model %s plugin options: %s", fc.path.c_str(), m.name.c_str(), l.c_str());
    }
    return RAD_OK;
}

}  // namespace rad::fleet
