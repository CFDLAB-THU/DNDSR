#include "CartesianTreeMesh.hpp"
#include "CartesianTreeArchive.tpp"
#include "CartesianTreeOutput.tpp"

namespace DNDS::Geom::Cartesian
{
    template void CartesianTreeMesh<2>::WriteArchive(Serializer::SerializerBaseSSP, const std::string &,
                                                     const Runtime::Array<uint8_t> &, DyadicTree::BalanceMode) const;
    template CartesianTreeMesh<2> CartesianTreeMesh<2>::ReadArchive(std::shared_ptr<Runtime::CommunicationContext>,
                                                                    Serializer::SerializerBaseSSP, const std::string &,
                                                                    Runtime::Array<uint8_t> &, Serializer::ArrayGlobalOffset,
                                                                    DyadicTree::BalanceMode *);
    template void CartesianTreeMesh<2>::WriteVTKHDF(std::string, std::string, double, const VTKHDFArrayList &,
                                                    const Runtime::Array<uint8_t> &, bool, const VTKHDFSettings &,
                                                    std::shared_ptr<Runtime::CommunicationContext>) const;
    template void CartesianTreeMesh<3>::WriteArchive(Serializer::SerializerBaseSSP, const std::string &,
                                                     const Runtime::Array<uint8_t> &, DyadicTree::BalanceMode) const;
    template CartesianTreeMesh<3> CartesianTreeMesh<3>::ReadArchive(std::shared_ptr<Runtime::CommunicationContext>,
                                                                    Serializer::SerializerBaseSSP, const std::string &,
                                                                    Runtime::Array<uint8_t> &, Serializer::ArrayGlobalOffset,
                                                                    DyadicTree::BalanceMode *);
    template void CartesianTreeMesh<3>::WriteVTKHDF(std::string, std::string, double, const VTKHDFArrayList &,
                                                    const Runtime::Array<uint8_t> &, bool, const VTKHDFSettings &,
                                                    std::shared_ptr<Runtime::CommunicationContext>) const;
}
