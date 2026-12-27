// clang-format off
#include "../../../../src/DNDS/Core/CommunicationAnnotations.hpp"
#include <checked_system.hpp>
DNDS_LOCAL_OPERATOR int inspect_clean(int value) { return system_local(value); }
DNDS_LOCAL_OPERATOR void inspect_leak() { system_post(); }
DNDS_LOCAL_OPERATOR void inspect_opaque() { system_incomplete(); }
