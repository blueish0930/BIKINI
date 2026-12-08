# SPDX-License-Identifier: GPL-2.0-or-later
"""Simplified Chinese, Traditional Chinese, and Japanese for the workflow task nodes."""

_ROWS = """
Inspect Object|检查物体|檢查物件|オブジェクトを調べる
Event Hook|生命周期事件|生命週期事件|ライフサイクルイベント
Edit F-Curves|编辑动画曲线|編輯動畫曲線|F カーブを編集
Edit Armature|编辑骨架|編輯骨架|アーマチュアを編集
Viewport Playblast|视口拍屏|視埠拍攝|ビューポートプレビュー
Setup Text|设置文字|設定文字|テキストを設定
Viewport Display|视口显示|視埠顯示|ビューポート表示
Evaluated|使用求值结果|使用求值結果|評価後の形状
Bounds Min|包围盒最小值|邊界盒最小值|境界の最小値
Bounds Max|包围盒最大值|邊界盒最大值|境界の最大値
Bounds Center|包围盒中心|邊界盒中心|境界の中心
Ngon Count|多边面数|多邊面數|N ゴン数
UV Count|UV 贴图数|UV 貼圖數|UV マップ数
Modifier Count|修改器数量|修改器數量|モディファイアー数
Has Non-Uniform Scale|存在非均匀缩放|存在非均勻縮放|不均一スケールあり
On Save Pre|保存前|儲存前|保存前
On Save Post|保存后|儲存後|保存後
On Render Complete|渲染完成|算圖完成|レンダー完了時
On Render Write|渲染帧写入后|算圖影格寫入後|レンダーフレームの書き込み後
On Load Post|载入后|載入後|読み込み後
Data Path Filter|数据路径过滤|資料路徑篩選|データパスのフィルター
Add Cycles|添加循环|新增循環|サイクルを追加
Add Noise|添加噪波|新增雜訊|ノイズを追加
Clear Modifiers|清除修改器|清除修改器|モディファイアーをクリア
Shift Time|平移时间|平移時間|時間を移動
Scale Time|缩放时间|縮放時間|時間を拡大縮小
Set Interpolation|设置插值|設定插值|補間を設定
Sample To Keys|采样转关键帧|取樣轉關鍵影格|サンプルをキーに変換
Before Mode|起始前模式|起始前模式|開始前のモード
After Mode|结束后模式|結束後模式|終了後のモード
Repeat Offset|偏移重复|偏移重複|オフセット付きリピート
Noise Scale|噪波比例|雜訊比例|ノイズのスケール
Noise Strength|噪波强度|雜訊強度|ノイズの強さ
Noise Phase|噪波相位|雜訊相位|ノイズの位相
Blend Type|混合类型|混合類型|ブレンドタイプ
Pivot Frame|基准帧|基準影格|基準フレーム
Add Bone|添加骨骼|新增骨骼|ボーンを追加
Set Bone|设置骨骼|設定骨骼|ボーンを設定
Remove Bone|移除骨骼|移除骨骼|ボーンを削除
Symmetrize|对称化|對稱化|対称化
Align Roll|对齐滚转|對齊滾轉|ロールを揃える
Head|骨头|骨頭|ヘッド
Tail|骨尾|骨尾|テール
Roll|滚转|滾轉|ロール
Parent Bone|父骨骼|父骨骼|親ボーン
Use Connect|连接父骨骼|連接父骨骼|親ボーンに接続
Use Deform|参与变形|參與變形|変形に使用
Roll Type|滚转类型|滾轉類型|ロールタイプ
Negative X|从负 X 镜像|從負 X 鏡像|負の X から反転
Positive X|从正 X 镜像|從正 X 鏡像|正の X から反転
Global Pos Z|全局 +Z|全域 +Z|グローバル +Z
Global Neg Z|全局 −Z|全域 −Z|グローバル −Z
Global Pos Y|全局 +Y|全域 +Y|グローバル +Y
Global Neg Y|全局 −Y|全域 −Y|グローバル −Y
Local Pos Z|局部 +Z|區域 +Z|ローカル +Z
Shading Mode|着色模式|著色模式|シェーディングモード
Show Overlays|显示叠加层|顯示疊加層|オーバーレイを表示
Show Wireframe|显示线框|顯示線框|ワイヤーフレームを表示
Burn-In Stamp|烧录标记|燒錄標記|スタンプを焼き込み
Stamp Note|标记备注|標記備註|スタンプのメモ
Body Text|文字内容|文字內容|本文
Font File|字体文件|字型檔案|フォントファイル
Bevel Depth|倒角深度|倒角深度|ベベル深度
Align X|水平对齐|水平對齊|水平方向に整列
Align Y|垂直对齐|垂直對齊|垂直方向に整列
Top Baseline|首行基线|首行基線|最初の行のベースライン
Bottom Baseline|末行基线|末行基線|最後の行のベースライン
Justify|两端对齐|左右對齊|両端揃え
Flush|字符均分|字元均分|均等割り付け
Display Type|显示类型|顯示類型|表示タイプ
Show Wire|显示线框|顯示線框|ワイヤーを表示
Show Name|显示名称|顯示名稱|名前を表示
Show In Front|前置显示|前置顯示|最前面に表示
Set Object Color|设置物体颜色|設定物件顏色|オブジェクトカラーを設定
Object Color|物体颜色|物件顏色|オブジェクトカラー
Hide Viewport|在视口隐藏|在視埠隱藏|ビューポートで非表示
Hide Render|在渲染中隐藏|在算圖中隱藏|レンダーで非表示
Selectable|可选择|可選取|選択可能
Read object transforms, world bounds, and geometry statistics.|读取物体变换、世界空间包围盒和几何统计。|讀取物件變換、世界空間邊界盒與幾何統計。|オブジェクトの変換、ワールド境界、ジオメトリ統計を読み取ります。
Object to inspect.|要检查的物体。|要檢查的物件。|調べるオブジェクトです。
Include geometry produced by modifiers and animation.|读取修改器和动画求值后的几何体。|讀取修改器與動畫求值後的幾何體。|モディファイアーやアニメーションの評価結果を含めます。
Object name.|物体的名称。|物件的名稱。|オブジェクトの名前です。
Blender object type identifier.|Blender 的物体类型标识。|Blender 的物件類型識別碼。|Blender オブジェクトのタイプ識別子です。
Local position.|局部位置。|區域位置。|ローカル位置です。
Local Euler angles in radians.|局部欧拉角，单位为弧度。|區域歐拉角，單位為弧度。|ラジアン単位のローカルオイラー角です。
Local scale on each axis.|各轴的局部缩放。|各軸的區域縮放。|各軸のローカルスケールです。
Size of the world-space bounding box.|世界空间包围盒的尺寸。|世界空間邊界盒的尺寸。|ワールド空間の境界ボックスの大きさです。
Smallest world coordinate on each axis.|各轴的最小世界坐标。|各軸的最小世界座標。|各軸の最小ワールド座標です。
Largest world coordinate on each axis.|各轴的最大世界坐标。|各軸的最大世界座標。|各軸の最大ワールド座標です。
Center of the world-space bounding box.|世界空间包围盒的中心。|世界空間邊界盒的中心。|ワールド空間の境界ボックスの中心です。
Number of mesh vertices.|网格的顶点数量。|網格的頂點數。|メッシュの頂点数です。
Number of mesh polygons.|网格的面数量。|網格的面數。|メッシュのポリゴン数です。
Number of triangles after tessellation.|网格三角化后的三角面数。|網格三角化後的三角面數。|三角形分割後の三角形の数です。
Number of mesh faces with at least five corners.|网格中有五个及以上拐角的面数。|網格中有五個及以上轉角的面數。|頂点が 5 つ以上ある面の数です。
Number of mesh UV maps.|网格的 UV 贴图数量。|網格的 UV 貼圖數。|メッシュの UV マップ数です。
Number of material slots.|材质槽数量。|材質槽數量。|マテリアルスロット数です。
Number of modifiers on the object.|物体上的修改器数量。|物件上的修改器數量。|オブジェクトのモディファイアー数です。
Whether world-space scale differs between axes.|世界空间的各轴缩放是否不同。|世界空間的各軸縮放是否不同。|ワールド空間で軸ごとのスケールが異なるかを示します。
Start an execution branch when a selected Blender lifecycle event occurs.|选定的 Blender 生命周期事件发生时执行分支。|選定的 Blender 生命週期事件發生時執行分支。|選択した Blender のライフサイクルイベントで分岐を開始します。
Choose which Blender event starts this branch.|选择启动该分支的 Blender 事件。|選擇啟動此分支的 Blender 事件。|この分岐を開始する Blender のイベントを選びます。
Allow this hook to run while its task tree is armed.|任务树处于监听状态时允许触发此事件。|任務樹處於監聽狀態時允許觸發此事件。|タスクツリーが待機中のときにこのフックの実行を許可します。
Start the connected branch when Blender dispatches the selected event.|Blender 派发所选事件时执行已连接的分支。|Blender 傳送所選事件時執行已連接的分支。|Blender が選択したイベントを送ると接続先の分岐を開始します。
Path of the current Blend file or the render frame just written.|当前 Blend 文件或刚写出的渲染帧路径。|目前 Blend 檔案或剛寫入的算圖影格路徑。|現在の Blend ファイルか、直前に書き込んだレンダーフレームのパスです。
Modify animation curves, keyframe timing, and interpolation.|修改动画曲线、关键帧时间和插值。|修改動畫曲線、關鍵影格時間與插值。|アニメーションカーブ、キーの時間、補間を編集します。
Objects whose action curves are edited.|要编辑动作曲线的物体。|要編輯動作曲線的物件。|アクションカーブを編集するオブジェクトです。
Choose how to edit the matching animation curves.|选择如何编辑匹配的动画曲线。|選擇如何編輯相符的動畫曲線。|該当するアニメーションカーブの編集方法を選びます。
Match animation RNA paths using wildcards.|使用通配符匹配动画的 RNA 路径。|使用萬用字元比對動畫的 RNA 路徑。|ワイルドカードでアニメーションの RNA パスを照合します。
Extrapolation before the first key.|首个关键帧之前的外推模式。|首個關鍵影格之前的外插模式。|最初のキーより前の外挿です。
Extrapolation after the last key.|末个关键帧之后的外推模式。|末個關鍵影格之後的外插模式。|最後のキーより後の外挿です。
Time scale of the noise pattern.|噪波的时间比例。|雜訊的時間比例。|ノイズパターンの時間スケールです。
Amplitude of the noise factor.|噪波的振幅。|雜訊的振幅。|ノイズ係数の振幅です。
Phase used to shift the noise pattern.|用于偏移噪波图案的相位。|用於偏移雜訊樣式的相位。|ノイズパターンを移動する位相です。
Combine the noise with the underlying animation value.|将噪波与原动画值混合。|將雜訊與原動畫值混合。|ノイズと元のアニメーション値を合成します。
Move the keys and handles by this number of frames.|将关键帧与手柄移动指定的帧数。|將關鍵影格與控制柄移動指定的影格數。|キーとハンドルを指定したフレーム数だけ移動します。
Multiply the time between keys and the pivot.|按倍率缩放关键帧到基准帧的时间。|按倍率縮放關鍵影格到基準影格的時間。|キーと基準フレームの間隔に倍率を掛けます。
Anchor frame for time scaling.|缩放时间时保持固定的帧。|縮放時間時保持固定的影格。|時間の拡大縮小で固定するフレームです。
Choose interpolation between existing keys.|选择已有关键帧之间的插值。|選擇現有關鍵影格之間的插值。|既存のキー間の補間を選びます。
First frame included in sampling.|采样的第一帧。|取樣的第一個影格。|サンプリングの最初のフレームです。
Last frame included in sampling.|采样的最后一帧。|取樣的最後一個影格。|サンプリングの最後のフレームです。
Frames between sampled keys.|采样关键帧的间隔帧数。|取樣關鍵影格之間的間隔。|サンプルキー間のフレーム数です。
Create, edit, mirror, or align bones in an armature.|创建、编辑、镜像或对齐骨架中的骨骼。|建立、編輯、鏡像或對齊骨架中的骨骼。|アーマチュアのボーンを作成、編集、反転、整列します。
Armature objects to edit.|要编辑的骨架物体。|要編輯的骨架物件。|編集するアーマチュアオブジェクトです。
Choose the edit to apply to the armature.|选择要对骨架进行的操作。|選擇要對骨架進行的操作。|アーマチュアに適用する編集操作を選びます。
Name of the bone. Leave empty to select all for mirroring or roll alignment.|骨骼名称。镜像或对齐滚转时，留空则选择全部骨骼。|骨骼名稱。鏡像或對齊滾轉時，留空會選取全部骨骼。|ボーン名です。対称化やロール揃えでは空欄で全ボーンを選びます。
Bone head in armature-local coordinates.|骨头在骨架局部空间中的坐标。|骨頭在骨架區域空間中的座標。|アーマチュアローカル座標でのボーンヘッドです。
Bone tail in armature-local coordinates.|骨尾在骨架局部空间中的坐标。|骨尾在骨架區域空間中的座標。|アーマチュアローカル座標でのボーンテールです。
Roll angle around the bone's length.|沿骨骼长度轴的滚转角。|沿骨骼長度軸的滾轉角。|ボーンの長さ方向の軸回りのロール角です。
Parent bone name. Leave empty to preserve the existing parent.|父骨骼名称，留空保留已有父级。|父骨骼名稱，留空保留現有父級。|親ボーン名です。空欄の場合は既存の親を維持します。
Connect the bone head to the parent tail.|将骨头连接到父骨骼的骨尾。|將骨頭連接到父骨骼的骨尾。|ボーンヘッドを親のテールに接続します。
Allow this bone to deform geometry.|允许该骨骼使几何体变形。|允許此骨骼使幾何體變形。|このボーンによるジオメトリの変形を許可します。
Choose the direction to mirror bones across X.|选择沿 X 轴镜像骨骼的方向。|選擇沿 X 軸鏡像骨骼的方向。|X 軸でボーンを反転する方向を選びます。
Axis and space used to recalculate roll.|用于重算滚转的轴和坐标空间。|用於重算滾轉的軸與座標空間。|ロールの再計算に使う軸と空間です。
Capture a viewport preview or render a Workbench preview in background mode.|拍摄视口预览，或在后台使用 Workbench 渲染预览。|拍攝視埠預覽，或在背景使用 Workbench 算圖。|ビューポートを撮影し、バックグラウンドでは Workbench でプレビューをレンダーします。
Output file or animation path prefix.|输出文件或动画的路径前缀。|輸出檔案或動畫的路徑前綴。|出力ファイルかアニメーションの出力先の接頭辞です。
Capture the scene frame range instead of a single frame.|拍摄场景的整个帧范围。|拍攝場景的整個影格範圍。|シーンのフレーム範囲を撮影します。
Camera to use for the preview, or the current camera when empty.|指定预览相机，留空时使用当前相机。|指定預覽攝影機，留空時使用目前攝影機。|プレビュー用カメラです。空欄なら現在のカメラを使います。
Choose the viewport shading mode used for the capture.|选择拍屏使用的视口着色模式。|選擇拍攝使用的視埠著色模式。|撮影時のビューポートシェーディングを選びます。
Include viewport overlays in a windowed capture.|窗口拍屏时包含视口叠加层。|視窗拍攝時包含視埠疊加層。|ウィンドウでの撮影時にオーバーレイを含めます。
Display wireframes over shaded objects.|在已着色物体上叠加线框。|在已著色物件上疊加線框。|シェーディングしたオブジェクトにワイヤーを重ねます。
Burn frame number, camera, and filename into the preview.|在预览上烧录帧号、相机和文件名。|在預覽上燒錄影格編號、攝影機與檔名。|フレーム番号、カメラ、ファイル名をプレビューに焼き込みます。
Additional text to burn into the preview.|烧录到预览上的附加文字。|燒錄至預覽的附加文字。|プレビューに焼き込む追加のテキストです。
Absolute image or animation output path.|图像或动画输出的绝对路径。|影像或動畫輸出的絕對路徑。|画像またはアニメーションの絶対出力パスです。
Set the content, font, geometry, and alignment of text objects.|设置文字物体的内容、字体、几何和对齐。|設定文字物件的內容、字型、幾何與對齊。|テキストオブジェクトの内容、フォント、形状、配置を設定します。
Text objects to edit.|要编辑的文字物体。|要編輯的文字物件。|編集するテキストオブジェクトです。
Text content, including line breaks.|文字内容，支持换行。|文字內容，支援換行。|改行を含むテキストの内容です。
Font file to load, or leave empty to retain the current font.|要加载的字体文件，留空保留当前字体。|要載入的字型檔案，留空保留目前字型。|読み込むフォントです。空欄なら現在のフォントを維持します。
Size of the text.|文字的大小。|文字的大小。|テキストのサイズです。
Depth of the text extrusion.|文字挤出的深度。|文字擠出的深度。|テキストを押し出す深さです。
Round the edges by this depth.|按指定深度对文字边缘倒角。|按指定深度對文字邊緣倒角。|指定した深さで輪郭の角を丸めます。
Choose horizontal text alignment.|选择文字的水平对齐方式。|選擇文字的水平對齊方式。|テキストの水平方向の配置を選びます。
Choose vertical text alignment.|选择文字的垂直对齐方式。|選擇文字的垂直對齊方式。|テキストの垂直方向の配置を選びます。
Change object visibility, selection, and viewport drawing options.|修改物体的可见性、选择与视口显示设置。|修改物件的可見性、選取與視埠顯示設定。|オブジェクトの表示、選択、ビューポート描画を変更します。
Objects whose viewport or render display is changed.|要修改视口或渲染显示的物体。|要修改視埠或算圖顯示的物件。|ビューポートやレンダーでの表示を変更するオブジェクトです。
Choose how the objects are drawn in the viewport.|选择物体在视口中的绘制方式。|選擇物件在視埠中的繪製方式。|ビューポートでのオブジェクトの描画方法を選びます。
Draw an object wireframe overlay.|叠加物体的线框。|疊加物件的線框。|オブジェクトのワイヤーを重ねて描画します。
Display object names in the viewport.|在视口显示物体名称。|在視埠顯示物件名稱。|ビューポートにオブジェクト名を表示します。
Draw the objects in front of other geometry.|在其他几何体前面绘制这些物体。|在其他幾何體前方繪製這些物件。|他の形状より手前にオブジェクトを描画します。
Write the specified object display color.|设置指定的物体显示颜色。|設定指定的物件顯示顏色。|指定したオブジェクト表示色を設定します。
Color used by object-color viewport shading.|视口着色采用物体颜色时使用的值。|視埠著色採用物件顏色時使用的值。|ビューポートでオブジェクトカラーを使うときの色です。
Hide the objects in every viewport.|在所有视口中隐藏这些物体。|在所有視埠中隱藏這些物件。|すべてのビューポートでオブジェクトを非表示にします。
Exclude the objects from renders.|在渲染时隐藏这些物体。|在算圖時隱藏這些物件。|オブジェクトをレンダー対象から除外します。
Allow the objects to be selected.|允许选择这些物体。|允許選取這些物件。|オブジェクトの選択を許可します。
Dimensions|尺寸|尺寸|寸法
Event|事件|事件|イベント
Extrude|挤出|擠出|押し出し
Face Count|面数|面數|面数
Frame Offset|帧偏移|影格偏移|フレームオフセット
Material Count|材质槽数量|材質槽數量|マテリアルスロット数
Triangle Count|三角面数|三角面數|三角形数
Vertex Count|顶点数|頂點數|頂点数
Bottom|底部|底部|下
Bounds|包围盒|邊界盒|境界
Center|居中|置中|中央
Left|左侧|左側|左
Multiply|相乘|相乘|乗算
Rendered|渲染|算圖|レンダー
Right|右侧|右側|右
Solid|实体|實體|ソリッド
Subtract|减去|減去|減算
Textured|纹理|紋理|テクスチャ
Top|顶部|頂部|上
Wire|线框|線框|ワイヤー
Listening|监听中|監聽中|待機中
"""

_ENUM_ROWS = """
Run before Blender writes a Blend file.|在写入 Blend 文件前运行。|在寫入 Blend 檔案前執行。|Blend ファイルを書き込む前に実行します。
Run after Blender writes a Blend file.|在写入 Blend 文件后运行。|在寫入 Blend 檔案後執行。|Blend ファイルを書き込んだ後に実行します。
Run when a render job finishes successfully.|渲染任务成功完成时运行。|算圖工作成功完成時執行。|レンダージョブが正常に完了したときに実行します。
Run after a render frame is written to disk.|渲染帧写入磁盘后运行。|算圖影格寫入磁碟後執行。|レンダーフレームをディスクに書き込んだ後に実行します。
Run after a new Blend file is loaded in this session.|在此会话中重新载入已启用监听的 Blend 工程后运行。|在此工作階段重新載入已啟用監聽的 Blend 專案後執行。|このセッションで待機中の Blend プロジェクトを再読み込みした後に実行します。
Repeat keyframes outside their original range.|在原有范围以外重复关键帧。|在原有範圍以外重複關鍵影格。|元の範囲外でキーを繰り返します。
Add procedural noise to the animation values.|为动画值添加程序化噪波。|為動畫值新增程序化雜訊。|アニメーション値にプロシージャルノイズを追加します。
Remove all modifiers from the matching curves.|移除匹配曲线上的所有修改器。|移除相符曲線上的所有修改器。|該当するカーブからすべてのモディファイアーを削除します。
Move keyframes and handles by a frame offset.|按指定帧偏移移动关键帧和手柄。|依指定影格偏移移動關鍵影格與控制柄。|指定したフレーム数だけキーとハンドルを移動します。
Scale keyframe timing around the pivot frame.|围绕基准帧缩放关键帧时间。|繞基準影格縮放關鍵影格時間。|基準フレームを中心にキーの時間を拡大縮小します。
Change interpolation on existing keyframes.|更改已有关键帧的插值。|變更現有關鍵影格的插值。|既存のキーの補間を変更します。
Sample the evaluated curve and replace the selected interval with keys.|采样求值后的曲线，并在选定范围内写入关键帧。|取樣求值後的曲線，並在選定範圍寫入關鍵影格。|評価したカーブをサンプリングし、指定区間をキーに置換します。
Repeat the same values each cycle.|每一轮重复相同的值。|每輪重複相同的值。|周期ごとに同じ値を繰り返します。
Offset each cycle by the difference between the first and last values.|每轮按首尾值之差偏移。|每輪依首尾值之差偏移。|最初と最後の値の差で周期ごとにオフセットします。
Reverse the curve direction on alternating cycles.|每隔一轮反转曲线方向。|每隔一輪反轉曲線方向。|周期ごとに交互にカーブの向きを反転します。
Disable cycling on this side.|在曲线这一侧停用循环。|在曲線此側停用循環。|カーブのこの側のサイクルを無効にします。
Use the noise modifier result as the curve value.|使用噪波修改器的结果作为曲线值。|使用雜訊修改器的結果作為曲線值。|ノイズモディファイアーの結果をカーブ値にします。
Add the noise contribution to the curve value.|将噪波贡献加到曲线值上。|將雜訊貢獻加到曲線值。|カーブ値にノイズを加算します。
Subtract the noise contribution from the curve value.|从曲线值中减去噪波贡献。|從曲線值減去雜訊貢獻。|カーブ値からノイズを減算します。
Multiply the curve value by noise.|将曲线值与噪波相乘。|將曲線值與雜訊相乘。|カーブ値にノイズを乗算します。
Interpolate with the keyframe handles.|使用关键帧手柄进行插值。|使用關鍵影格控制柄進行插值。|キーフレームのハンドルで補間します。
Interpolate along a straight line between keys.|在关键帧之间使用直线插值。|在關鍵影格之間使用直線插值。|キーの間を直線で補間します。
Hold the value until the next key.|保持当前值，直到下一个关键帧。|保持目前值，直到下一個關鍵影格。|次のキーまで値を固定します。
Create a bone from the supplied head and tail.|使用输入的骨头和骨尾位置创建骨骼。|使用輸入的骨頭與骨尾位置建立骨骼。|指定されたヘッドとテールからボーンを作成します。
Update the named bone in Edit Mode.|在编辑模式下更新命名的骨骼。|在編輯模式更新命名的骨骼。|編集モードで指定のボーンを更新します。
Delete the named bone.|删除指定骨骼。|刪除指定骨骼。|指定したボーンを削除します。
Mirror selected bones across the armature X axis.|沿骨架 X 轴镜像所选骨骼。|沿骨架 X 軸鏡像所選骨骼。|アーマチュアの X 軸を基準に選択ボーンを反転します。
Recalculate roll for the selected bones.|重算所选骨骼的滚转角。|重算所選骨骼的滾轉角。|選択したボーンのロールを再計算します。
Mirror from negative X to positive X.|从负 X 一侧镜像到正 X。|從負 X 一側鏡像至正 X。|負の X 側から正の X 側へ反転します。
Mirror from positive X to negative X.|从正 X 一侧镜像到负 X。|從正 X 一側鏡像至負 X。|正の X 側から負の X 側へ反転します。
Align roll to positive global Z.|将滚转对齐全局正 Z。|將滾轉對齊全域正 Z。|ロールをグローバルの正の Z に合わせます。
Align roll to negative global Z.|将滚转对齐全局负 Z。|將滾轉對齊全域負 Z。|ロールをグローバルの負の Z に合わせます。
Align roll to positive global Y.|将滚转对齐全局正 Y。|將滾轉對齊全域正 Y。|ロールをグローバルの正の Y に合わせます。
Align roll to negative global Y.|将滚转对齐全局负 Y。|將滾轉對齊全域負 Y。|ロールをグローバルの負の Y に合わせます。
Align roll to positive local Z.|将滚转对齐局部正 Z。|將滾轉對齊區域正 Z。|ロールをローカルの正の Z に合わせます。
Use solid Workbench shading.|使用 Workbench 实体着色。|使用 Workbench 實體著色。|Workbench のソリッドシェーディングを使用します。
Draw geometry as edges in the viewport.|在视口中以边线绘制几何体。|在視埠中以邊線繪製幾何體。|ジオメトリをビューポートで辺として描画します。
Preview materials in a windowed viewport.|在窗口视口中预览材质。|在視窗視埠中預覽材質。|ウィンドウのビューポートでマテリアルをプレビューします。
Use rendered shading in a windowed viewport.|在窗口视口中使用渲染着色。|在視窗視埠中使用算圖著色。|ウィンドウのビューポートでレンダリング表示を使用します。
Align each line to the left.|让每一行靠左对齐。|讓每一行靠左對齊。|各行を左揃えにします。
Center the text on the selected axis.|在选定轴上居中文字。|在選定軸上將文字置中。|選択した軸でテキストを中央揃えにします。
Align each line to the right.|让每一行靠右对齐。|讓每一行靠右對齊。|各行を右揃えにします。
Expand word spaces to fill the line width.|扩展单词间距以填满行宽。|擴展單詞間距以填滿行寬。|単語間隔を広げて行幅いっぱいに揃えます。
Distribute characters across the line width.|将字符均匀分布到整行宽度。|將字元平均分布於整行寬度。|文字を行幅全体に均等に配置します。
Align to the baseline of the first line.|对齐到第一行的基线。|對齊至第一行的基線。|最初の行のベースラインに揃えます。
Align to the top of the text block.|对齐到文字块顶部。|對齊至文字區塊頂部。|テキストブロックの上端に揃えます。
Align to the bottom of the text block.|对齐到文字块底部。|對齊至文字區塊底部。|テキストブロックの下端に揃えます。
Align to the baseline of the last line.|对齐到最后一行的基线。|對齊至最後一行的基線。|最後の行のベースラインに揃えます。
Preserve the current viewport display mode.|保留当前视口显示模式。|保留目前視埠顯示模式。|現在のビューポート表示モードを維持します。
Allow the object to display textures.|允许物体显示贴图。|允許物件顯示貼圖。|オブジェクトのテクスチャ表示を許可します。
Draw the object as edges.|以边线绘制物体。|以邊線繪製物件。|オブジェクトを辺として描画します。
Draw only the object's bounds.|仅绘制物体的包围盒。|僅繪製物件的邊界盒。|オブジェクトの境界のみ描画します。
Listen for Blender lifecycle events in this task tree|在此任务树中监听 Blender 生命周期事件|在此任務樹中監聽 Blender 生命週期事件|このタスクツリーで Blender のライフサイクルイベントを監視します
Workbench uses solid shading when no 3D viewport is available|没有 3D 视口时，Workbench 使用实体着色|沒有 3D 視埠時，Workbench 使用實體著色|3D ビューポートがない場合、Workbench はソリッド表示を使用します
"""

ENTRIES = {
    english: (hans, hant, japanese)
    for english, hans, hant, japanese in (
        row.split("|") for row in (_ROWS + _ENUM_ROWS).strip().splitlines() if row
    )
}
