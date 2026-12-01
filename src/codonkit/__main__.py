#!/usr/bin/env python3
"""
CodonKit Module Entry Point

This module makes ``python -m codonkit`` equivalent to the installed
``codonkit`` command while keeping command implementation in
:mod:`codonkit.cli` for direct unit testing.

:Created: July 20, 2026
:Updated: July 20, 2026
:Author: Naveen Duhan
:Version: 1.0.0
"""

from .cli import main

raise SystemExit(main())
