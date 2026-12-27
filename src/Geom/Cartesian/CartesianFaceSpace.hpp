#pragma once

#include "CartesianCellSpace.hpp"
#include "Geom/Access/GeometryRows.hpp"
#include <map>

namespace DNDS::Geom::Cartesian
{
    /// Optional field space on the base mesh's integration faces. The face
    /// view sorts ghosts by key, while EntitySpace sorts by owner and row.
    template <int dim>
    class CartesianFaceSpace
    {
        CartesianCellSpace<dim> _base;
        EntitySpace _faces;
        std::vector<index> _fieldRow, _meshFace;

    public:
        explicit CartesianFaceSpace(CartesianCellSpace<dim> base)
            : _base(std::move(base)), _faces(_base.Cells().CreateSibling(EntityKind::Face, _base.Mesh().AcquireRead().HostView().ownedFaces))
        {
            const auto &tree = _base.Mesh().Topology();
            const auto context = tree.Context();
            const auto read = _base.Mesh().AcquireRead();
            const auto mesh = read.HostView();
            // The face owner is authoritative for its current field row.
            std::vector<std::array<index, dim + 3>> requests;
            std::vector<std::vector<index>> peers;
            std::map<FaceKey<dim>, index> owned;
            context->LocalStage([&]
                                {
                peers.resize(tree.Size());
                for (index face = 0; face < mesh.ownedFaces; ++face)
                    owned.emplace(mesh.IntegrationFaceKey(face), _faces.LocalToGlobal(face));
                for (index face = mesh.ownedFaces; face < mesh.localFaces; ++face)
                {
                    const auto key = mesh.IntegrationFaceKey(face);
                    peers[mesh.faceOwners(face, 0)].push_back(index(requests.size()));
                    auto &request = requests.emplace_back();
                    request[0] = face;
                    request[1] = key.axis;
                    request[2] = key.level;
                    std::copy(key.anchor.begin(), key.anchor.end(), request.begin() + 3);
                } });
            const auto incoming = Setup::ExchangeRecords(context, requests, peers);
            std::vector<std::array<index, 2>> replies;
            context->LocalStage([&]
                                {
                for (auto &peer : peers) peer.clear();
                const auto read = incoming.rows.Read();
                const auto rows = ReadGeometryRows<dim + 3>(read);
                for (int rank = 0; rank < tree.Size(); ++rank)
                    for (index i = incoming.sourceOffsets[rank]; i < incoming.sourceOffsets[rank + 1]; ++i)
                    {
                        const auto row = rows[i];
                        FaceKey<dim> key;
                        key.axis = uint8_t(row[1]);
                        key.level = uint8_t(row[2]);
                        std::copy_n(row.begin() + 3, dim, key.anchor.begin());
                        peers[rank].push_back(index(replies.size()));
                        replies.push_back({row[0], owned.at(key)});
                    } });
            const auto returned = Setup::ExchangeRecords(context, replies, peers);
            std::vector<index> ghosts;
            context->LocalStage([&]
                                {
                const auto read = returned.rows.Read();
                const auto rows = ReadGeometryRows<2>(read);
                for (index i = 0; i < returned.rows.RowCount(); ++i)
                    ghosts.push_back(rows(i, 1)); });
            _faces = _faces.WithGhosts(ghosts);
            context->LocalStage([&]
                                {
                DNDS_check_throw_info(_faces.NumLocal() == mesh.localFaces, "face ownership is not bijective");
                _fieldRow.resize(size_t(mesh.localFaces), UnInitIndex);
                _meshFace.resize(size_t(mesh.localFaces), UnInitIndex);
                for (index face = 0; face < mesh.ownedFaces; ++face)
                    _fieldRow[face] = _meshFace[face] = face;
                const auto read = returned.rows.Read();
                const auto rows = ReadGeometryRows<2>(read);
                for (index i = 0; i < returned.rows.RowCount(); ++i)
                {
                    const auto face = rows(i, 0);
                    const auto local = _faces.GlobalToLocal(rows(i, 1)).value();
                    DNDS_check_throw_info(_fieldRow.at(face) == UnInitIndex && _meshFace.at(local) == UnInitIndex, "duplicate face mapping");
                    _fieldRow[face] = local;
                    _meshFace[local] = face;
                } });
        }
        const EntitySpace &Faces() const { return _faces; }
        const CartesianCellSpace<dim> &Base() const { return _base; }
        index FieldRow(index face) const { return _fieldRow.at(size_t(face)); }
        index MeshFace(index fieldRow) const { return _meshFace.at(size_t(fieldRow)); }
    };
}
