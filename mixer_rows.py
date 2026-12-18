"""Four-row Q8 down projection with cooperative residual and norm teams."""

from random import Random

from hc_rows import Trial as BaseTrial

# Rows per tile, normalization teams per tile, output neurons per SIMD group.
# A team is eight SIMD groups. All teams read each other's normalized tiles.
TILES = {
    "single": (1, 1, 2),
    "narrow": (2, 1, 1),
    "reuse": (2, 1, 2),
    "wide2": (2, 1, 4),
    "teams": (2, 2, 1),
    "teams2": (2, 2, 2),
    "four": (4, 2, 1),
    "pairreuse": (2, 1, 2),
    "pairteams": (2, 2, 1),
}
ARMS = ("native", "mirror", *TILES)
PREFIXES = tuple(TILES)
REPS = 8


def schedule(site):
    rng = Random(918410 + site)
    for _ in range(REPS // 2):
        names = list(ARMS)
        rng.shuffle(names)
        yield from names
        yield from reversed(names)


SOURCE = r"""
    constexpr int E = M / TEAMS;
    constexpr int outputs = 8 * TEAMS * RPS;
    static_assert(M % TEAMS == 0 && 256 / outputs >= 8, "invalid tile");
    const int stream = threadgroup_position_in_grid.y % 4;
    const int block = threadgroup_position_in_grid.y / 4;
    const int first = threadgroup_position_in_grid.z * M;
    const int warp = simdgroup_index_in_threadgroup;
    const int lane = thread_index_in_simdgroup;
    const int team = warp / 8;
    const int tid = thread_index_in_threadgroup % 256;
    const int neuron = block * outputs + warp * RPS;
    threadgroup float sq[M*8];
    threadgroup T normed[M*2048];
    float data[E][8], weights[8];
    T residue[E], normalized[E];
    const float epsilon = eps[0];
    for(int j=0; j<8; ++j)
        weights[j] = float(norm[stream*2048+tid+j*256]);
    for(int b=0; b<E; ++b) {
        int u = b*TEAMS + team;
        int row = first + u;
        float ss = 0;
        float g = WRITE ? float(gate[row*4+stream]) : 0.0f;
        residue[b] = T(0);
        normalized[b] = T(0);
        for (int j=0; j<8; ++j) {
            int k = tid + j*256;
            T v = flat[row*8192+stream*2048+k];
            if (WRITE) v=T(float(v) + float(T(float(branch[row*2048+k])*g)));
            if (j==block) residue[b]=v;
            float a=float(v);
            data[b][j]=a;
            ss += a*a;
        }
        float sum=simd_sum(ss);
        if(lane==0) sq[u*8+warp%8]=sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(int b=0; b<E; ++b) {
        int u=b*TEAMS+team;
        float total=0;
        for(int j=0;j<8;++j) total+=sq[u*8+j];
        float factor=metal::rsqrt(total/2048.0f+epsilon);
        for(int j=0;j<8;++j) {
            T y=T(data[b][j]*factor*(1.0f+weights[j]));
            normed[u*2048+tid+j*256]=y;
            if (j==block) normalized[b]=y;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (neuron<256) {
        float acc[M][RPS]={};
        for(int z=0;z<2048;z+=256) {
            int p=z+lane*8;
            float vals[M][8], sums[M];
            for(int u=0;u<M;++u)
                sums[u]=hc_load_vector_tg<T,8,8>(normed+u*2048+p,vals[u]);
            for(int j=0;j<RPS;++j) {
                int k=(neuron+j)*8192+stream*2048+p;
                const device uint8_t* bytes=(const device uint8_t*)dw+k;
                float a=float(ds[k/64]), b=float(db[k/64]);
                for(int u=0;u<M;++u)
                    acc[u][j]+=hc_qdot<8,8>(bytes,vals[u],a,b,sums[u]);
            }
        }
        for(int u=0;u<M;++u)
            for(int j=0;j<RPS;++j) {
                float z=simd_sum(acc[u][j]);
                if(lane==0) partial[((first+u)*4+stream)*260+neuron+j]=z;
            }
    } else if (INJECT && warp<4) {
        float acc[M]={};
        for(int z=0;z<2048;z+=128) {
            int p=z+lane*4;
            int k=warp*8192+stream*2048+p;
            const device uint8_t* bytes=(const device uint8_t*)gw+k;
            float a=float(gs[k/64]), b=float(gb[k/64]);
            for(int u=0;u<M;++u) {
                float vals[4];
                float sum=hc_load_vector_tg<T,4,8>(normed+u*2048+p,vals);
                acc[u]+=hc_qdot<4,8>(bytes,vals,a,b,sum);
            }
        }
        for(int u=0;u<M;++u) {
            float z=simd_sum(acc[u]);
            if(lane==0) partial[((first+u)*4+stream)*260+256+warp]=z;
        }
    }
    if(block<8)
        for(int b=0;b<E;++b){
            int k=(first+b*TEAMS+team)*8192+stream*2048+tid+block*256;
            normalized_out[k]=normalized[b];
            STORE_RESIDUAL
        }
"""


def project(
    h, mx, tile, module, flat, write, rows, hc, hidden, rank, dtype, down, inject
):
    if (
        (rows, hc, hidden, rank) != (4, 4, 2048, 256)
        or flat.shape != (4, 8192)
        or flat.dtype != dtype
        or dtype != mx.bfloat16
    ):
        raise RuntimeError("Unexpected mixer input")
    m, teams, rps = tile
    writing = write is not None
    if writing and (
        [x.shape for x in write] != [(4, 2048), (4, 4)]
        or any(x.dtype != dtype for x in write)
    ):
        raise RuntimeError("Unexpected pending residual")
    tensors = []
    for proj, n in ((down, 256), (inject, 4)):
        if proj is None and n == 4:
            tensors.extend(tensors[:3])
            continue
        if not (
            proj.bits == 8
            and proj.mode == "affine"
            and proj.group_size == 64
            and proj.weight.shape == (n, 2048)
            and proj.weight.dtype == mx.uint32
            and proj.scales.shape == proj.biases.shape == (n, 128)
            and proj.scales.dtype == proj.biases.dtype == dtype
        ):
            raise RuntimeError("Unsupported mixer projection")
        tensors.extend([proj.weight, proj.scales, proj.biases])
    kernel = h._kernel(
        f"lab_joint_mix_{int(writing)}",
        "flat branch gate norm eps dw ds db gw gs gb".split(),
        ["normalized_out", "partial"] + (["written"] if writing else []),
        SOURCE.replace("STORE_RESIDUAL", "written[k]=residue[b];" if writing else ""),
        header=h._V2_HEADER,
    )
    threads = 256 * teams
    result = kernel(
        inputs=[
            flat,
            *(write or (flat, flat)),
            module.hc_norm.weight,
            h._eps_array(module),
            *tensors,
        ],
        template=[
            ("T", dtype),
            ("M", m),
            ("TEAMS", teams),
            ("RPS", rps),
            ("WRITE", int(writing)),
            ("INJECT", int(inject is not None)),
        ],
        grid=(
            threads,
            4 * (256 // (8 * teams * rps) + int(inject is not None)),
            4 // m,
        ),
        threadgroup=(threads, 1, 1),
        output_shapes=[(4, 8192), (4, 4, 260)] + ([(4, 8192)] if writing else []),
        output_dtypes=[dtype, mx.float32] + ([dtype] if writing else []),
    )
    return (result[2] if writing else None), result[0], result[1]


class Trial(BaseTrial):
    def run_down(self, h, down, args):
        if self.arm in TILES:
            return project(h, self.mx, TILES[self.arm], *args)
        return down(*args)
