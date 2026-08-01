cuda_tile.module @kernels {
  entry @_static_persistent_matmul_kernel(%arg0: tile<ptr<f32>>, %arg1: tile<i32>, %arg2: tile<i32>, %arg3: tile<i32>, %arg4: tile<i32>, %arg5: tile<ptr<f32>>, %arg6: tile<i32>, %arg7: tile<i32>, %arg8: tile<i32>, %arg9: tile<i32>, %arg10: tile<ptr<f32>>, %arg11: tile<i32>, %arg12: tile<i32>, %arg13: tile<i32>, %arg14: tile<i32>, %arg15: tile<i32>, %arg16: tile<i32>, %arg17: tile<i32>, %arg18: tile<i32>, %arg19: tile<i32>, %arg20: tile<i32>, %arg21: tile<i1>, %arg22: tile<i1>, %arg23: tile<i32>, %arg24: tile<i32>) optimization_hints=<sm_100 = {num_cta_in_cga = 4, occupancy = 1}> {
    %0 = make_token : token
    %cst_128_i32 = constant <i32: 128> : tile<i32>
    %cst_512_i32 = constant <i32: 512> : tile<i32>
    %cst_64_i32 = constant <i32: 64> : tile<i32>
    %cst_8_i32 = constant <i32: 8> : tile<i32>
    %assume = assume div_by<16>, %arg0 : tile<ptr<f32>>
    %assume_0 = assume bounded<0, ?>, %arg1 : tile<i32>
    %assume_assume = assume div_by<16>, %assume_0 : tile<i32>
    %assume_1 = assume bounded<0, ?>, %arg2 : tile<i32>
    %assume_assume_2 = assume div_by<16>, %assume_1 : tile<i32>
    %assume_3 = assume bounded<0, ?>, %arg3 : tile<i32>
    %assume_assume_4 = assume div_by<4>, %assume_3 : tile<i32>
    %tview = make_tensor_view %assume, shape = [%assume_assume, %assume_assume_2], strides = [%assume_assume_4, 1] : tile<i32> -> tensor_view<?x?xf32, strides=[?,1]>
    %assume_5 = assume div_by<16>, %arg5 : tile<ptr<f32>>
    %assume_6 = assume bounded<0, ?>, %arg6 : tile<i32>
    %assume_assume_7 = assume div_by<16>, %assume_6 : tile<i32>
    %assume_8 = assume bounded<0, ?>, %arg7 : tile<i32>
    %assume_assume_9 = assume div_by<16>, %assume_8 : tile<i32>
    %assume_10 = assume bounded<0, ?>, %arg8 : tile<i32>
    %assume_assume_11 = assume div_by<4>, %assume_10 : tile<i32>
    %tview_12 = make_tensor_view %assume_5, shape = [%assume_assume_7, %assume_assume_9], strides = [%assume_assume_11, 1] : tile<i32> -> tensor_view<?x?xf32, strides=[?,1]>
    %assume_13 = assume div_by<16>, %arg10 : tile<ptr<f32>>
    %assume_14 = assume bounded<0, ?>, %arg11 : tile<i32>
    %assume_assume_15 = assume div_by<16>, %assume_14 : tile<i32>
    %assume_16 = assume bounded<0, ?>, %arg12 : tile<i32>
    %assume_assume_17 = assume div_by<16>, %assume_16 : tile<i32>
    %assume_18 = assume bounded<0, ?>, %arg13 : tile<i32>
    %assume_assume_19 = assume div_by<4>, %assume_18 : tile<i32>
    %tview_20 = make_tensor_view %assume_13, shape = [%assume_assume_15, %assume_assume_17], strides = [%assume_assume_19, 1] : tile<i32> -> tensor_view<?x?xf32, strides=[?,1]>
    %blockId_x, %blockId_y, %blockId_z = get_tile_block_id : tile<i32>
    %1 = divi %arg15, %cst_128_i32 signed rounding<positive_inf> : tile<i32>
    %2 = divi %arg16, %cst_512_i32 signed rounding<positive_inf> : tile<i32>
    %3 = divi %arg17, %cst_64_i32 signed rounding<positive_inf> : tile<i32>
    %4 = muli %1, %2 : tile<i32>
    %gridSize_x, %gridSize_y, %gridSize_z = get_num_tile_blocks : tile<i32>
    %5 = muli %cst_8_i32, %2 : tile<i32>
    %cst_0_i32 = constant <i32: 0> : tile<i32>
    %cst_0_i32_21 = constant <i32: 0> : tile<i32>
    %6 = cmpi less_than %5, %cst_0_i32_21, signed : tile<i32> -> tile<i1>
    %cst_0_f32 = constant <f32: 0.000000e+00> : tile<128x512xf32>
    %cst_0_i32_22 = constant <i32: 0> : tile<i32>
    %cst_1_i32 = constant <i32: 1> : tile<i32>
    %for = for %loopIdx in (%blockId_x to %4, step %gridSize_x) : tile<i32> iter_values(%iterArg0 = %0) -> (token) {
      %7 = divi %loopIdx, %5 signed rounding<negative_inf> : tile<i32>
      %8 = muli %7, %cst_8_i32 : tile<i32>
      %9 = subi %1, %8 : tile<i32>
      %10 = mini %9, %cst_8_i32 signed : tile<i32>
      %11 = remi %loopIdx, %10 signed : tile<i32>
      %12 = cmpi less_than %11, %cst_0_i32, signed : tile<i32> -> tile<i1>
      %13 = cmpi less_than %10, %cst_0_i32, signed : tile<i32> -> tile<i1>
      %14 = xori %12, %13 : tile<i1>
      %15 = cmpi not_equal %11, %cst_0_i32, signed : tile<i32> -> tile<i1>
      %16 = andi %14, %15 : tile<i1>
      %17 = addi %11, %10 : tile<i32>
      %18 = select %16, %17, %11 : tile<i1>, tile<i32>
      %19 = addi %8, %18 : tile<i32>
      %20 = remi %loopIdx, %5 signed : tile<i32>
      %21 = cmpi less_than %20, %cst_0_i32_21, signed : tile<i32> -> tile<i1>
      %22 = xori %21, %6 : tile<i1>
      %23 = cmpi not_equal %20, %cst_0_i32_21, signed : tile<i32> -> tile<i1>
      %24 = andi %22, %23 : tile<i1>
      %25 = addi %20, %5 : tile<i32>
      %26 = select %24, %25, %20 : tile<i1>, tile<i32>
      %27 = divi %26, %10 signed rounding<negative_inf> : tile<i32>
      %for_23 = for %loopIdx_24 in (%cst_0_i32_22 to %3, step %cst_1_i32) : tile<i32> iter_values(%iterArg0_25 = %cst_0_f32) -> (tile<128x512xf32>) {
        %pview_26 = make_partition_view %tview : partition_view<tile=(128x64), padding_value = zero, tensor_view<?x?xf32, strides=[?,1]>>
        %tile, %result_token = load_view_tko weak %pview_26[%19, %loopIdx_24] token = %0 : partition_view<tile=(128x64), padding_value = zero, tensor_view<?x?xf32, strides=[?,1]>>, tile<i32> -> tile<128x64xf32>, token
        %pview_27 = make_partition_view %tview_12 : partition_view<tile=(64x512), padding_value = zero, tensor_view<?x?xf32, strides=[?,1]>>
        %tile_28, %result_token_29 = load_view_tko weak %pview_27[%loopIdx_24, %27] token = %0 : partition_view<tile=(64x512), padding_value = zero, tensor_view<?x?xf32, strides=[?,1]>>, tile<i32> -> tile<64x512xf32>, token
        %29 = ftof %tile  : tile<128x64xf32> -> tile<128x64xtf32>
        %30 = ftof %tile_28  : tile<64x512xf32> -> tile<64x512xtf32>
        %31 = mmaf %29, %30, %iterArg0_25 : tile<128x64xtf32>, tile<64x512xtf32>, tile<128x512xf32>
        continue %31 : tile<128x512xf32>
      }
      %pview = make_partition_view %tview_20 : partition_view<tile=(128x512), tensor_view<?x?xf32, strides=[?,1]>>
      %28 = store_view_tko weak %for_23, %pview[%19, %27] token = %iterArg0 : tile<128x512xf32>, partition_view<tile=(128x512), tensor_view<?x?xf32, strides=[?,1]>>, tile<i32> -> token
      continue %28 : token
    }
    return
  }
}
