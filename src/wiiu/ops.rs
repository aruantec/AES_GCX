//! Numbers of the GX2 functions. The name of an import is looked up once when a title is
//! loaded. Signatures: the public WUT headers `include/gx2/*.h` and `include/gx2r/*.h`,
//! https://github.com/devkitPro/wut (v1.9.2).

macro_rules! operations {
    ($($name:ident)*) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
        #[repr(u16)]
        pub(super) enum Op { $($name,)* }
        const TABLE: &[(Op, &str)] = &[$((Op::$name, stringify!($name)),)*];
    };
}

// Display lists in memory contain these numbers. A new order needs a new state version.
operations! {
    // Recorded in display lists.
    GX2CallDisplayList GX2SetContextState GX2SetDefaultState GX2SetColorBuffer
    GX2SetDepthBuffer GX2SetViewport GX2SetScissor GX2SetVertexShader GX2SetPixelShader
    GX2SetGeometryShader GX2SetFetchShader GX2SetAttribBuffer GX2SetVertexTexture
    GX2SetPixelTexture GX2SetGeometryTexture GX2SetVertexSampler GX2SetPixelSampler
    GX2SetGeometrySampler GX2SetVertexUniformBlock GX2SetPixelUniformBlock
    GX2SetGeometryUniformBlock GX2SetVertexUniformReg GX2SetPixelUniformReg
    GX2SetVertexSamplerBorderColor GX2SetPixelSamplerBorderColor
    GX2SetGeometrySamplerBorderColor GX2SetDepthStencilControlReg GX2SetBlendControlReg
    GX2SetBlendConstantColorReg GX2SetAlphaTestReg GX2SetAlphaToMaskReg GX2SetColorControlReg
    GX2SetTargetChannelMasksReg GX2SetPolygonControlReg GX2SetPolygonOffsetReg
    GX2SetStencilMaskReg GX2SetRasterizerClipControlEx GX2SetPrimitiveRestartIndex
    GX2SetShaderModeEx GX2SetPointLimitsReg GX2SetPointSizeReg GX2SetLineWidthReg
    GX2SetSpecialState GX2SetAAMaskReg GX2SetTessellation GX2SetMinTessellationLevel GX2SetMaxTessellationLevel
    GX2SetGeometryShaderInputRingBuffer GX2SetGeometryShaderOutputRingBuffer
    GX2SetStreamOutEnable GX2SetStreamOutBuffer GX2SetStreamOutContext GX2SaveStreamOutContext
    GX2DrawEx2 GX2DrawIndexedEx2 GX2ClearColor GX2ClearDepthStencilEx GX2CopySurface
    GX2ResolveAAColorBuffer GX2ExpandAAColorBuffer GX2ExpandDepthBuffer
    GX2CopyColorBufferToScanBuffer GX2QueryBegin GX2QueryEnd GX2QueryBeginConditionalRender
    GX2QueryEndConditionalRender GX2SubmitUserTimeStamp GX2SampleTopGPUCycle GX2SampleBottomGPUCycle

    // Other forms of the functions above.
    GX2DirectCallDisplayList GX2CopyDisplayList GX2DrawEx GX2DrawIndexedEx
    GX2DrawIndexedImmediateEx GX2ClearBuffersEx GX2CopySurfaceEx GX2SetDepthStencilControl
    GX2SetDepthOnlyControl GX2SetBlendControl GX2SetBlendConstantColor GX2SetAlphaTest
    GX2SetAlphaToMask GX2SetColorControl GX2SetTargetChannelMasks GX2SetCullOnlyControl
    GX2SetPolygonControl GX2SetPolygonOffset GX2SetStencilMask GX2SetRasterizerClipControl
    GX2SetRasterizerClipControlHalfZ GX2SetPointLimits GX2SetPointSize GX2SetLineWidth
    GX2SetAAMask GX2SetViewportReg GX2SetScissorReg GX2RSetVertexUniformBlock
    GX2RSetPixelUniformBlock GX2RSetGeometryUniformBlock GX2ConvertDepthBufferToTextureSurface

    // Not recorded.
    GX2BeginDisplayListEx GX2EndDisplayList GX2GetDisplayListWriteStatus
    GX2GetCurrentDisplayList GX2Init GX2Shutdown GX2Flush GX2ResetGPU GX2GetMainCoreId
    GX2Invalidate GX2DrawDone GX2WaitTimeStamp GX2GetRetiredTimeStamp
    GX2GetLastSubmittedTimeStamp GX2GPUTimeToCPUTime GX2WaitForFlip GX2SetSwapInterval
    GX2GetSwapInterval GX2SwapScanBuffers GX2GetSwapStatus GX2GetLastFrame
    GX2GetLastFrameGamma GX2SetEventCallback GX2GetEventCallback GX2SetTVEnable GX2SetDRCEnable
    GX2SetTVBuffer GX2SetDRCBuffer GX2SetTVScale GX2SetDRCScale GX2SetTVGamma GX2SetDRCGamma
    GX2GetSystemTVScanMode GX2GetSystemTVAspectRatio GX2GetSystemDRCMode
    GX2GetSystemDRCScanMode GX2SetDRCConnectCallback GX2TempGetGPUVersion
    GX2SetupContextStateEx GX2GetContextStateDisplayList GX2GetVertexShaderGPRs
    GX2GetVertexShaderStackEntries GX2GetPixelShaderGPRs GX2GetPixelShaderStackEntries
    GX2GetGeometryShaderGPRs GX2GetGeometryShaderStackEntries
    GX2CalcGeometryShaderInputRingBufferSize GX2CalcGeometryShaderOutputRingBufferSize
    GX2CalcFetchShaderSizeEx GX2InitFetchShaderEx GX2SetClearDepth GX2SetClearStencil
    GX2SetClearDepthStencil GX2GetSurfaceFormatBits GX2AllocateTilingApertureEx
    GX2FreeTilingAperture GX2InitSamplerLOD
    GX2RBeginDisplayListEx GX2REndDisplayList GX2RCallDisplayList GX2RDirectCallDisplayList
    GX2RSetAttributeBuffer GX2RDrawIndexed GX2RSetDebugOptions GX2PatchDisplayList
    GX2QueryGetOcclusionResult GX2GetCurrentScanBuffer GX2MarkScanBufferCopied
    GX2WaitForFreeScanBuffer GX2SetGPUTimeout GX2GetGPUTimeout GX2SetMiscParam GX2GetMiscParam
    GX2SetDefaultAllocator GX2SetDebugMode GX2SetVerifyLevel GX2SetVerifyCallback
    GX2SetAAMode GX2SetComputeShader GX2SetHiStencilInfo
    GX2DebugTagUserString GX2DebugTagUserStringVA GX2PrintGPUStatus
    GX2GetSurfaceMipPitch GX2GetSurfaceMipSliceSize GX2GetSurfaceSwizzleOffset
    GX2SurfaceIsCompressed
    GX2CalcSurfaceSizeAndAlignment GX2SetSurfaceSwizzle GX2GetSurfaceSwizzle GX2InitTextureRegs
    GX2InitColorBufferRegs GX2InitDepthBufferRegs GX2InitDepthBufferHiZEnable
    GX2CalcDepthBufferHiZInfo GX2CalcColorBufferAuxInfo GX2CalcTVSize GX2CalcDRCSize
    GX2InitSampler GX2InitSamplerClamping GX2InitSamplerXYFilter GX2InitSamplerZMFilter
    GX2InitSamplerBorderType GX2InitSamplerDepthCompare
    GX2InitAlphaTestReg GX2InitAlphaToMaskReg GX2InitBlendConstantColorReg
    GX2InitBlendControlReg GX2InitColorControlReg GX2InitDepthStencilControlReg
    GX2InitPolygonControlReg GX2InitPolygonOffsetReg GX2InitStencilMaskReg
    GX2InitTargetChannelMasksReg GX2InitScissorReg GX2InitViewportReg
    GX2RSetAllocator GX2RCreateBuffer GX2RCreateBufferUserMemory GX2RDestroyBufferEx
    GX2RBufferExists GX2RGetBufferAlignment GX2RGetBufferAllocationSize GX2RInvalidateBuffer
    GX2RLockBufferEx GX2RUnlockBufferEx GX2RCreateSurface GX2RCreateSurfaceUserMemory
    GX2RDestroySurfaceEx GX2RInvalidateSurface GX2RLockSurfaceEx GX2RUnlockSurfaceEx
    GX2RInvalidateMemory GX2RIsUserMemory
    OSScreenInit OSScreenShutdown OSScreenGetBufferSizeEx OSScreenSetBufferEx
    OSScreenClearBufferEx OSScreenPutPixelEx OSScreenFlipBuffersEx OSScreenEnableEx
    DCFlushRange DCStoreRange DCFlushRangeNoSync DCStoreRangeNoSync DCInvalidateRange
}

/// The last function that can stand in a display list.
const RECORDED: u16 = Op::GX2SampleBottomGPUCycle as u16;

impl Op {
    #[inline]
    pub fn new(id: u16) -> Option<Self> {
        TABLE.get(usize::from(id)).map(|t| t.0)
    }
    pub fn find(name: &str) -> Option<Self> {
        TABLE.iter().find(|t| t.1 == name).map(|t| t.0)
    }
    pub fn name(self) -> &'static str {
        TABLE[self as usize].1
    }
    #[inline]
    pub fn recorded(self) -> bool {
        self as u16 <= RECORDED
    }
}

#[test]
fn numbers_and_names_match() {
    for (i, (op, name)) in TABLE.iter().enumerate() {
        assert_eq!(*op as usize, i);
        assert_eq!(Op::new(i as u16), Some(*op));
        assert_eq!(Op::find(name), Some(*op));
    }
    assert_eq!(Op::new(TABLE.len() as u16), None);
    assert!(!Op::GX2DirectCallDisplayList.recorded());
}
