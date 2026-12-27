#pragma once

/// Document an ABI handle or buffer that must retain its raw type.
/// dnds-pointer-check reports each exception on the declaration it covers.
/// The annotation does not change storage, lifetime or target ABI.
#if defined(__clang__) && !defined(__CUDACC__)
#    define DNDS_RAW_POINTER(category, reason) [[clang::annotate("dnds_raw_pointer:" #category ":" reason)]]
#else
#    define DNDS_RAW_POINTER(category, reason)
#endif
