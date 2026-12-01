#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""GAIA benchmark adapter for AgentSysPerf.

GAIA benchmark evaluates AI assistants on real-world questions that can require
multi-step reasoning, web browsing, tool use, and interpreting attached files.
"""

from .adapter import GAIAAdapter

__all__ = ["GAIAAdapter"]
