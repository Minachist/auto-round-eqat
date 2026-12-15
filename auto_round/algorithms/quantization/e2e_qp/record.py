# Copyright (c) 2026 Minachist
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Writing a checkpoint directory: filled next to its destination, renamed into place when complete.

A writer fills a hidden partial directory next to dst (partial_dir), checks it and renames it to dst (publish), so a
run cut short leaves no dst.
"""

from __future__ import annotations

import datetime
import json
import os


def write_json_atomic(path: str, obj) -> str:
    """Write JSON to path through a temporary file in the same directory, fsync'd, then renamed over path."""
    tmp = f"{path}.tmp-{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False, default=str)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return path


def partial_dir(dst: str) -> str:
    """The directory a writer fills before renaming it to dst: next to dst (same file system), one per attempt."""
    dst = os.path.abspath(dst.rstrip("/"))
    stamp = datetime.datetime.now().astimezone().strftime("%Y%m%d-%H%M%S")
    return os.path.join(os.path.dirname(dst), f".{os.path.basename(dst)}.partial-{stamp}-{os.getpid()}")


def publish(partial: str, dst: str) -> str:
    """Rename a filled and checked partial directory to dst. Refuses when dst exists (never mixes two attempts)."""
    dst = os.path.abspath(dst.rstrip("/"))
    if os.path.exists(dst):
        raise FileExistsError(f"{dst} exists: the attempt stays in {partial}")
    os.rename(partial, dst)
    return dst
