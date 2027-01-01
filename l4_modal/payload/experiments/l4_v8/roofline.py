#!/usr/bin/env python3
"""Transparent analytical lower bounds; NOT measured performance."""
import json
import math

BW=300e9
FP16=121e12
FP32=30.3e12
H,D,C,K=16,128,6144,4
L2=48*2**20

def row(label,nbytes,notes,flops=None,peak=None):
    d=dict(workload=label,minimum_tensor_traffic_bytes=nbytes,
           bandwidth_floor_ms=1000*nbytes/BW,l2_ratio=nbytes/L2,assumption=notes)
    if flops is not None:
        d.update(flops=flops,compute_floor_ms=1000*flops/peak,
                 ideal_roofline_floor_ms=max(d["bandwidth_floor_ms"],1000*flops/peak))
    return d

def occupancy(threads,registers,shared):
    # Approximate upper bound, 64K registers, 48 warps, 24 CTAs and 100 KiB SMEM.
    # Round registers/warp to 256; does not model SM partition allocation.
    warps=math.ceil(threads/32)
    alloc=math.ceil(registers*32/256)*256*warps
    blocks=min(24,48//warps,65536//max(1,alloc),102400//max(1,shared+1024))
    return dict(threads=threads,regs_per_thread=registers,shared_bytes=shared,
                blocks_upper_bound=blocks,resident_warps_upper_bound=blocks*warps)

def main():
    results=[]
    for B in (64,512):
        state=B*H*D*D*4
        results.append(row(f"gdn_decode B{B}",2*state+B*(C+H*2+H*D)*2,
             "one FP32 state read and write + BF16 activations; assumes DRAM traffic, ignores caches and gate weights"))
        results.append(row(f"conv1d_decode B{B}",B*C*(2*K+2)*2+C*K*2,
             "one conv-state read/write and x/y read/write; weight once"))
    for B,T in ((64,512),(1,16384)):
        results.append(row(f"conv1d_prefill {B}x{T}",B*T*C*4+B*C*K*2+C*K*2,
             "x read and y/state write, ignoring overlapping reads"))
        n=B*H*math.ceil(T/32)
        flops=n*(6*32*D*D+2*32*32*D)
        results.append(row(f"gdn_prefill {B}x{T}",(B*T*C+B*T*H*D)*2+B*H*D*D*4,
             "compulsory tensor traffic and FP16 recurrence WMMA FLOPs only; excludes factorization, workspace traffic and gate math",
             flops,FP16))
    for N in (1024,1048576):
        results.append(row(f"gated_rmsnorm N{N}",N*D*6+D*4,
              "two BF16 inputs, one BF16 output, weight once"))
    # Peak overlap of prepare q/k/v and factor outputs (not full process memory).
    work=[]
    for B,T in [(64,512),(64,1024),(8,4096),(1,16384)]:
        g=max(1,min(B,32768//T))
        def bytes_for(b):
            P=math.ceil(T/32)*32
            rows=b*H*P
            return rows*(3*D*2+2*4+4*D+3*D*2+32*2)+b*H*(P//32)*4
        work.append(dict(batch=B,tokens=T,group=g,
                         v7_factor_peak_MiB=bytes_for(B)/2**20,
                         v8_group_factor_peak_MiB=bytes_for(g)/2**20))
    # Old approximate static shared upper bound includes both partial arrays
    # (compiler can optimize some unused storage); new partial reused.
    occ=[dict(variant=label,**occupancy(nt,r,sh))
         for label,nt,sh in [("V7 D9",512,2*16*128*4+2*128*4+128*4+12),
                            ("V8 Ada",256,8*4*16*4+4*16*4+2*128*4+8)]
         for r in (32,48,64,80)]
    print(json.dumps(dict(spec=dict(memory_bandwidth_Bps=BW,dense_fp16_FLOPs=FP16,
                                   fp32_FLOPs=FP32,l2_bytes=L2),
                         floors=results,prefill_workspace_estimates=work,occupancy_upper_bounds=occ,
                         note="Theoretical ideal lower bounds for equivalent DRAM traffic, not GPU timings or competition scores. Actual cache traffic can differ."),indent=2))
if __name__=="__main__": main()
