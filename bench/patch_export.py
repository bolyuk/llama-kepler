import sys
p = sys.argv[1]; s = open(p).read()
def rep(o, n):
    global s
    assert s.count(o) == 1, o[:60]
    s = s.replace(o, n)
rep("static void extract_graph_ops(ggml_cgraph * cgraph, const char * label, std::set<test_object> & tests) {",
    "static std::map<test_object, int> g_counts;\nstatic void extract_graph_ops(ggml_cgraph * cgraph, const char * label, std::set<test_object> & tests) {")
rep("        tests.insert(test);\n", "        tests.insert(test);\n        if (getenv(\"EXPORT_COUNT\") && strcmp(label, \"tg\") == 0) { g_counts[test]++; }\n")
rep('    extract_graph_ops(gf_pp, "pp", tests);', '    if (!getenv("EXPORT_TG_ONLY")) { extract_graph_ops(gf_pp, "pp", tests); }')
rep("    for (const auto& test : tests) {\n        test.serialize(f);\n    }\n",
    "    for (const auto& test : tests) {\n        test.serialize(f);\n    }\n    if (getenv(\"EXPORT_COUNT\")) {\n        std::ofstream fc(params.out_file + \".counts\");\n        for (const auto & test : tests) { fc << g_counts[test] << ' '; test.serialize(fc); }\n    }\n")
if "#include <map>" not in s: s = "#include <map>\n#include <cstring>\n" + s
open(p, "w").write(s); print("ok")
