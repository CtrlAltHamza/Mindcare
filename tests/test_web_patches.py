import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import apply_web_patches as P  # noqa: E402

CHAT = """import { useState } from 'react';
import {
  Send, Bot,
} from 'lucide-react';

const API_BASE = 'http://127.0.0.1:5000/api';
export default function Chat() {
  return (<div><span style={{ fontSize: 12 }}>100% Private</span>
  <p>All analysis runs locally on your device. Nothing is stored or sent to external servers.</p></div>);
}
"""
TW = """import React, { useState } from "react";
import { motion } from "framer-motion";

export default function T() {
  const go = async () => { const response = await fetch("http://127.0.0.1:5000/api/scrape/twitter", { method: "POST" }); };
}
"""
ASSESS = 'import { useState } from "react";\nconst API_BASE = "http://127.0.0.1:5000/api";\nfetch(`${API_BASE}/predict`);\n'
VIEW = "export const API_BASE = (typeof process !== 'undefined' && process.env.X) || 'http://127.0.0.1:5000/api';\n"
IMP = "import { API_BASE } from '../config';"


def test_api_base_constant_is_replaced_by_shared_config_and_privacy_copy_is_honest():
    out = P.patch_text(CHAT, IMP)
    assert IMP in out and "127.0.0.1" not in out
    assert "100% Private" not in out and "Nothing is stored" not in out and "not a medical diagnosis" in out


def test_inline_literal_becomes_template_and_import_is_added_after_last_import():
    out = P.patch_text(TW, IMP)
    assert "`${API_BASE}/scrape/twitter`" in out and "127.0.0.1" not in out
    assert out.index(IMP) > out.index('framer-motion') and out.index(IMP) < out.index("export default")


def test_double_quoted_constant_and_idempotence():
    out = P.patch_text(ASSESS, IMP)
    assert IMP in out and "127.0.0.1" not in out
    assert P.patch_text(out, IMP) == out
    assert P.patch_text(P.patch_text(CHAT, IMP), IMP) == P.patch_text(CHAT, IMP)


def test_files_that_define_their_own_fallback_are_left_alone():
    assert P.patch_text(VIEW, IMP) == VIEW


def test_relative_import_depth():
    assert P.rel_import("web/src/pages/Chat.js", "web/src") == "import { API_BASE } from '../config';"
    assert P.rel_import("web/src/App.js", "web/src") == "import { API_BASE } from './config';"
