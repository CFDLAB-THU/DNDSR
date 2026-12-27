#pragma once
/// Mark a rank-local entry point for the optional communication checker.
/// This contract includes deferred work and all transitive helpers. Include
/// no transfer, collective decision or cross-rank progress in such a body.
/// The matching effect marker identifies a provider primitive or wrapper.
/// Neither marker changes the ABI or enables communication at runtime.
#if defined(__clang__) && !defined(__CUDACC__)
#    define DNDS_LOCAL_OPERATOR [[clang::annotate("dnds_local_operator")]]
#    define DNDS_COMMUNICATION_EFFECT [[clang::annotate("dnds_communication_effect")]]
#else
#    define DNDS_LOCAL_OPERATOR
#    define DNDS_COMMUNICATION_EFFECT
#endif
