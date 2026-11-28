// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A hand-written SigV4 implementation used only by tests, as an independent check on the
//! signatures the shipped signer (the official AWS crates) produces.

pub(crate) mod sigv4;
