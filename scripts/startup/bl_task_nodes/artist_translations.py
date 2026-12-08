# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""Translations for the direct artist-tool nodes."""

_ROWS = """
Event Tick|每帧事件|每幀事件|フレームイベント
Delta Seconds|帧间秒数|幀間秒數|デルタ秒
Frame|帧|影格|フレーム
Time|时间|時間|時間
Tick|每帧|每幀|フレーム実行
Convert Object|转换物体类型|轉換物件類型|オブジェクトを変換
Parameter|参数|參數|パラメータ
Parameters|参数|參數|パラメータ
General|常规|一般|一般
Include|包含|包含|含める
Geometry|几何数据|幾何資料|ジオメトリ
Attributes|属性|屬性|属性
Transform|变换|變換|トランスフォーム
Compression|压缩|壓縮|圧縮
Animation|动画|動畫|アニメーション
Shape Keys|形态键|形態鍵|シェイプキー
Textures|纹理|紋理|テクスチャ
Sampling|采样|取樣|サンプリング
Light Paths|光程|光程|ライトパス
Subdivision|细分|細分|サブディビジョン
Advanced|高级|進階|詳細
Profile|截面|輪廓|断面
Shading|着色|著色|シェーディング
Create Primitive|创建基本体|建立基本體|プリミティブを作成
Get Object Data|读取物体数据|讀取物件資料|オブジェクトデータを取得
Set Object Data|写入物体数据|寫入物件資料|オブジェクトデータを設定
Geometry|几何体|幾何體|ジオメトリ
Data Type|数据类型|資料類型|データタイプ
Point Cloud|点云|點雲|ポイントクラウド
POINTCLOUD|点云|點雲|ポイントクラウド
Type of geometry data to generate|要生成的几何数据类型|要產生的幾何資料類型|生成するジオメトリデータの種類
Generate mesh geometry|生成网格几何数据|產生網格幾何資料|メッシュジオメトリを生成
Generate curve geometry|生成曲线几何数据|產生曲線幾何資料|カーブジオメトリを生成
Generate point cloud geometry|生成点云几何数据|產生點雲幾何資料|ポイントクラウドジオメトリを生成
Evaluated|评估后|評估後|評価済み
Keep Materials|保留材质|保留材質|マテリアルを保持
Share Data|共享数据|共用資料|データを共有
Vertices X|X 顶点数|X 頂點數|頂点数 X
Vertices Y|Y 顶点数|Y 頂點數|頂点数 Y
Start Handle|起点控制柄|起點控制柄|始点ハンドル
End Handle|终点控制柄|終點控制柄|終点ハンドル
Start Angle|起始角度|起始角度|開始角度
Sweep Angle|扫掠角度|掃掠角度|スイープ角度
Point Radius|点半径|點半徑|ポイント半径
Turns|圈数|圈數|回転数
GRID|网格|網格|グリッド
LINE|直线|直線|直線
CIRCLE|圆|圓|円
BEZIER|贝塞尔|貝茲|ベジエ
ARC|圆弧|圓弧|円弧
SPIRAL|螺旋|螺旋|らせん
SPHERE|球面|球面|球面
RANDOM|随机|隨機|ランダム
REPLACE|替换|取代|置換
APPEND|追加|附加|追加
Append geometry in object-local coordinates|在物体局部坐标中追加几何体|在物件區域座標中附加幾何體|ローカル座標でジオメトリを追加
Bezier end control point|贝塞尔终点|貝茲終點|ベジエの終点
Bezier end handle position|贝塞尔终点控制柄位置|貝茲終點控制柄位置|ベジエ終点ハンドル位置
Bezier start control point|贝塞尔起点|貝茲起點|ベジエの始点
Bezier start handle position|贝塞尔起点控制柄位置|貝茲起點控制柄位置|ベジエ始点ハンドル位置
Create a Bezier segment with editable endpoint handles|创建可编辑端点控制柄的贝塞尔曲线|建立可編輯端點控制柄的貝茲曲線|端点ハンドルを編集できるベジエ曲線を作成
Create a circular arc|创建圆弧|建立圓弧|円弧を作成
Create a cyclic polygonal circle|创建闭合多边形圆|建立封閉多邊形圓|閉じたポリゴン円を作成
Create a helical curve|创建螺旋曲线|建立螺旋曲線|らせん曲線を作成
Create a straight curve segment|创建直线段|建立直線段|直線セグメントを作成
Create a subdivided rectangular grid|创建细分矩形网格|建立細分矩形網格|分割した矩形グリッドを作成
Create points on a regular three-dimensional grid|创建规则三维网格点|建立規則三維網格點|規則的な三次元グリッド上にポイントを作成
Create seeded random points inside a box|按随机种子在方盒内生成点|依隨機種子在方盒內產生點|シードを使ってボックス内にランダムなポイントを作成
Curve samples per circle or turn, or Bezier evaluation resolution|每圈采样数或贝塞尔评估分辨率|每圈取樣數或貝茲評估解析度|円や回転あたりのサンプル数、またはベジエの評価解像度
Distribute points evenly on a sphere|在球面均匀分布点|在球面均勻分布點|球面にポイントを均等配置
Generate Mesh, Curve, or Point Cloud geometry without creating scene objects|生成网格、曲线或点云数据，不创建场景物体|產生網格、曲線或點雲資料，不建立場景物件|シーンオブジェクトを作らずメッシュ、カーブ、ポイントクラウドを生成
Generated geometry data; does not create a scene object|生成的几何数据，不创建场景物体|產生的幾何資料，不建立場景物件|生成したジオメトリデータ。シーンオブジェクトは作成しません
Geometry to replace or append to the target data|用于替换或追加的几何数据|用於取代或附加的幾何資料|対象データを置換または追加するジオメトリ
Grid vertices along the X axis|网格 X 方向顶点数|網格 X 方向頂點數|グリッドの X 方向の頂点数
Grid vertices along the Y axis|网格 Y 方向顶点数|網格 Y 方向頂點數|グリッドの Y 方向の頂点数
Independent local-space geometry data from the object|物体局部空间几何数据的独立副本|物件區域空間幾何資料的獨立副本|オブジェクトのローカル空間ジオメトリの独立コピー
Length of the straight curve|直线长度|直線長度|直線カーブの長さ
Number of points to generate|生成点数|產生點數|生成するポイント数
Number of turns in the spiral|螺旋圈数|螺旋圈數|らせんの回転数
Object whose geometry data is read|读取此物体的几何数据|讀取此物件的幾何資料|ジオメトリデータを取得するオブジェクト
Objects receiving geometry data|接收几何数据的物体|接收幾何資料的物件|ジオメトリデータを書き込むオブジェクト
Preserve existing material slots before incoming material slots|保留现有材质槽并追加输入材质|保留現有材質槽並附加輸入材質|既存のマテリアルスロットを保持して入力マテリアルを追加
Primitive geometry to generate|要生成的基本体几何类型|要產生的基本體幾何類型|生成するプリミティブの種類
Radius attribute assigned to generated points|生成点的半径属性|產生點的半徑屬性|生成するポイントの半径属性
Random point distribution seed|随机点分布种子|隨機點分布種子|ランダムなポイント配置のシード
Read final evaluated geometry, including modifiers and realized instances|读取修改器与实例实现后的最终几何|讀取修改器與實例實現後的最終幾何|モディファイアと実体化したインスタンスを含む評価済みジオメトリを取得
Read original or evaluated object geometry as reusable data|将原始或评估后物体几何读取为可复用数据|將原始或評估後物件幾何讀取為可重用資料|オリジナルまたは評価済みジオメトリを再利用できるデータとして取得
Replace existing data or append in local coordinates|替换现有数据或在局部坐标中追加|取代現有資料或在區域座標中附加|既存データを置換、またはローカル座標で追加
Replace or append geometry while preserving object transforms, hierarchy, and modifiers|替换或追加几何，保留物体变换、层级和修改器|取代或附加幾何，保留物件變換、階層和修改器|変換、階層、モディファイアを保持してジオメトリを置換または追加
Replace the object's geometry data|替换物体几何数据|取代物件幾何資料|オブジェクトのジオメトリデータを置換
Share identical geometry and material results between compatible targets|兼容目标间共享相同几何与材质结果|相容目標間共用相同幾何與材質結果|互換性のある対象間で同じジオメトリとマテリアル結果を共有
Signed angular span of the circular arc|圆弧的有向扫掠角度|圓弧的有向掃掠角度|円弧の符号付きスイープ角度
Starting angle of the circular arc|圆弧起始角度|圓弧起始角度|円弧の開始角度
Total height of the spiral|螺旋总高度|螺旋總高度|らせんの全体の高さ
Mesh Operations|网格操作|網格操作|メッシュ操作
UV Operations|UV 操作|UV 操作|UV 操作
Set Origin|设置原点|設定原點|原点を設定
Scene Cleanup|场景清理|場景清理|シーンクリーンアップ
Primitive|基本体|基本體|プリミティブ
Size|大小|大小|サイズ
Radius|半径|半徑|半径
Top Radius|顶部半径|頂部半徑|上面の半径
Minor Radius|管截面半径|管截面半徑|断面の半径
Depth|深度|深度|深さ
Segments|分段|分段|セグメント
Rings|环数|環數|リング数
Subdivisions|细分级别|細分層級|細分化レベル
Cuts|切割次数|切割次數|分割数
Smoothness|平滑度|平滑度|スムーズ量
Distance|距离|距離|距離
Inside|朝内|朝內|内側
Sides|边数|邊數|辺数
Angle Limit|角度限制|角度限制|角度制限
Island Margin|岛间距|島間距|アイランドの余白
Rotate|旋转|旋轉|回転
UV Name|UV 名称|UV 名稱|UV 名
Object Data|物体数据|物件資料|オブジェクトデータ
Materials|材质|材質|マテリアル
CUBE|立方体|立方體|立方体
PLANE|平面|平面|平面
UV_SPHERE|UV 球|UV 球|UV 球
ICO_SPHERE|棱角球|稜角球|ICO 球
CYLINDER|柱体|柱體|円柱
CONE|锥体|錐體|円錐
TORUS|环体|環體|トーラス
MONKEY|猴头|猴頭|モンキー
SHADE_SMOOTH|平滑着色|平滑著色|スムーズシェード
SHADE_FLAT|平直着色|平直著色|フラットシェード
SUBDIVIDE|细分|細分|細分化
TRIANGULATE|三角化|三角化|三角面化
TRIS_TO_QUADS|三角面转四边面|三角面轉四邊面|三角面を四角面に
MERGE_BY_DISTANCE|按距离合并|依距離合併|距離でマージ
RECALCULATE_NORMALS|重算法线|重算法線|法線を再計算
FLIP_NORMALS|翻转法线|翻轉法線|法線を反転
FILL_HOLES|填充洞|填補孔洞|穴をフィル
DELETE_LOOSE|删除松散几何体|刪除鬆散幾何體|ルーズを削除
JOIN_MESHES|合并网格|合併網格|メッシュを統合
SEPARATE_LOOSE|按松散块分离|依鬆散部分分離|構造的に分離したパーツ
CONVERT_TO_MESH|转为网格|轉為網格|メッシュに変換
SMART_UV_PROJECT|智能 UV 投射|智慧 UV 投射|スマート UV 投影
CUBE_PROJECT|立方体投射|立方體投射|キューブ投影
CYLINDER_PROJECT|柱体投射|柱體投射|円柱状投影
SPHERE_PROJECT|球体投射|球體投射|球状投影
PACK_ISLANDS|打包 UV 岛|封裝 UV 島|アイランドをパック
AVERAGE_ISLANDS_SCALE|平均岛缩放|平均島縮放|アイランドのスケールを平均化
RESET_UV|重置 UV|重設 UV|UV をリセット
ADD_UV_MAP|新建 UV 层|新增 UV 層|UV マップを追加
REMOVE_UV_MAP|删除 UV 层|刪除 UV 層|UV マップを削除
ORIGIN_TO_GEOMETRY|原点到几何中心|原點至幾何中心|原点をジオメトリへ
ORIGIN_TO_BOUNDS|原点到边界中心|原點至邊界中心|原点を境界の中心へ
ORIGIN_TO_BOTTOM|原点到底部中心|原點至底部中心|原点を底面の中心へ
ORIGIN_TO_CENTER_OF_MASS|原点到质心|原點至質心|原点を重心へ
ORIGIN_TO_CURSOR|原点到 3D 游标|原點至 3D 游標|原点を 3D カーソルへ
GEOMETRY_TO_ORIGIN|几何中心到原点|幾何中心至原點|ジオメトリを原点へ
PURGE_UNUSED_DATA|清理未使用数据|清理未使用資料|未使用データを削除
MAKE_SINGLE_USER|使数据独立化|使資料單一使用者化|シングルユーザー化
PACK_ALL_RESOURCES|打包全部资源|封裝全部資源|全リソースをパック
UNPACK_ALL_RESOURCES|解包全部资源|解開全部資源|全リソースを展開
MAKE_PATHS_RELATIVE|路径转为相对|路徑轉為相對|パスを相対化
MAKE_PATHS_ABSOLUTE|路径转为绝对|路徑轉為絕對|パスを絶対化
ALL|全部|全部|すべて
MESHES|网格|網格|メッシュ
MATERIALS|材质|材質|マテリアル
IMAGES|图像|影像|画像
Create a cube|创建立方体网格|建立立方體網格|立方体メッシュを作成します
Create a plane|创建平面网格|建立平面網格|平面メッシュを作成します
Create a UV sphere with segments and rings|按分段和环数创建 UV 球|依分段與環數建立 UV 球|セグメント数とリング数を指定して UV 球を作成します
Create an icosphere with subdivision levels|按细分级别创建棱角球|依細分層級建立稜角球|細分化レベルを指定して ICO 球を作成します
Create a cylinder|创建柱体网格|建立柱體網格|円柱メッシュを作成します
Create a cone or truncated cone|创建锥体或截锥|建立錐體或截錐|円錐または円錐台を作成します
Create a torus with major and minor radii|指定主半径与管截面半径创建环体|指定主半徑與管截面半徑建立環體|主半径と断面半径を指定してトーラスを作成します
Create the Suzanne monkey mesh|创建 Suzanne 猴头网格|建立 Suzanne 猴頭網格|スザンヌのモンキーメッシュを作成します
Smooth-shade all mesh faces|对全部网格面使用平滑着色|對全部網格面使用平滑著色|すべてのメッシュ面をスムーズシェードにします
Flat-shade all mesh faces|对全部网格面使用平直着色|對全部網格面使用平直著色|すべてのメッシュ面をフラットシェードにします
Subdivide all mesh edges and faces|细分全部网格边和面|細分全部網格邊與面|すべてのメッシュの辺と面を細分化します
Convert mesh faces to triangles|将网格面转换为三角面|將網格面轉為三角面|メッシュの面を三角面に変換します
Join compatible triangles into quads|将兼容三角面合并为四边面|將相容三角面合併為四邊面|結合可能な三角面を四角面にします
Merge vertices within the distance threshold|合并距离阈值以内的顶点|合併距離閾值內的頂點|距離のしきい値以内にある頂点をマージします
Recalculate consistent mesh face normals|重新计算一致的网格面法线|重新計算一致的網格面法線|メッシュ面の法線を一貫した向きに再計算します
Reverse mesh face winding|反转网格面的顶点顺序|反轉網格面的頂點順序|メッシュ面の頂点順序を反転します
Fill boundary holes up to the specified side count|填充边数不超过指定值的边界洞|填補邊數不超過指定值的邊界孔洞|指定した辺数以下の境界の穴をフィルします
Delete loose vertices and edges|删除松散顶点与边|刪除鬆散頂點與邊|ルーズ頂点と辺を削除します
Join target meshes into the first target object|将目标网格合并到第一个目标物体|將目標網格合併至第一個目標物件|対象メッシュを最初の対象オブジェクトに統合します
Separate disconnected mesh islands into objects|将不连通的网格块分离成物体|將不連通的網格部分分離成物件|接続していないメッシュのパーツをオブジェクトに分離します
Convert target objects to meshes|将目标物体转换为网格|將目標物件轉為網格|対象オブジェクトをメッシュに変換します
Automatically project UVs using an angle limit|根据角度限制自动投射 UV|依角度限制自動投射 UV|角度制限に基づいて UV を自動投影します
Project UVs from the six sides of a cube|从立方体六面投射 UV|從立方體六面投射 UV|立方体の六面から UV を投影します
Project UVs around a cylinder|围绕柱体投射 UV|環繞柱體投射 UV|円柱状に UV を投影します
Project UVs around a sphere|围绕球体投射 UV|環繞球體投射 UV|球状に UV を投影します
Pack all UV islands into the unit square|将全部 UV 岛打包到单位正方形|將全部 UV 島封裝至單位正方形|すべての UV アイランドを単位正方形にパックします
Normalize UV island scale by surface area|按表面积统一 UV 岛的缩放比例|依表面積統一 UV 島的縮放比例|表面積に基づいて UV アイランドのスケールを揃えます
Reset each face to the full UV square|将每个面重置为完整 UV 正方形|將每個面重設為完整 UV 正方形|各面を UV 正方形全体にリセットします
Create a named UV map if it does not exist|指定名称的 UV 层不存在时创建|指定名稱的 UV 層不存在時建立|指定名の UV マップがなければ作成します
Remove the named UV map if present|移除存在的指定名称 UV 层|移除存在的指定名稱 UV 層|指定名の UV マップがあれば削除します
Move the origin to the median of geometry|将原点移到几何体中点|將原點移至幾何體中點|原点をジオメトリの中点に移動します
Move the origin to the local bounding box center|将原点移到局部边界框中心|將原點移至區域邊界框中心|原点をローカル境界ボックスの中心に移動します
Move the origin to the world-space bottom center|将原点移到世界坐标下的底部中心|將原點移至世界座標下的底部中心|原点をワールド座標の底面中心に移動します
Move the origin to the surface center of mass|将原点移到表面积质心|將原點移至表面積質心|原点を表面の重心に移動します
Move the origin to the scene 3D cursor|将原点移到场景 3D 游标|將原點移至場景 3D 游標|原点をシーンの 3D カーソルに移動します
Move geometry to the current object origin|将几何体移到当前物体原点|將幾何體移至目前物件原點|ジオメトリを現在のオブジェクト原点に移動します
Recursively remove unused local datablocks, preserving fake users|递归清理未使用的本地数据，保留伪用户|遞迴清理未使用的本機資料，保留偽使用者|未使用のローカルデータを再帰的に削除し、フェイクユーザーを保持します
Make target object data or materials independent|使目标物体的数据或材质独立|使目標物件的資料或材質獨立|対象オブジェクトのデータやマテリアルを独立させます
Pack all supported external resources into the blend file|将全部支持的外部资源打包进工程|將全部支援的外部資源封裝至工程|対応するすべての外部リソースを blend ファイルにパックします
Unpack packed resources beside the saved blend file|在已保存工程旁解包资源|在已儲存工程旁解開資源|保存済み blend ファイルの隣にリソースを展開します
Make resource paths relative to the saved blend file|将资源路径转为相对已保存工程的路径|將資源路徑轉為相對已儲存工程的路徑|リソースのパスを保存済み blend ファイルからの相対パスにします
Make resource paths absolute|将资源路径转为绝对路径|將資源路徑轉為絕對路徑|リソースのパスを絶対パスにします
All unused local datablock types|全部未使用的本地数据类型|全部未使用的本機資料類型|すべての未使用ローカルデータ型
Unused mesh datablocks|未使用的网格数据|未使用的網格資料|未使用のメッシュデータ
Unused material datablocks|未使用的材质数据|未使用的材質資料|未使用のマテリアルデータ
Unused image datablocks|未使用的图像数据|未使用的影像資料|未使用の画像データ
Newly created primitive object|新创建的基本体物体|新建立的基本體物件|新しく作成したプリミティブオブジェクト
Mesh primitive to create|要创建的网格基本体|要建立的網格基本體|作成するメッシュプリミティブ
Name assigned to the new primitive|新基本体的名称|新基本體的名稱|新しいプリミティブの名前
Target collection, or the active scene collection when empty|目标集合；为空时使用活动场景集合|目標集合；為空時使用作用中場景集合|対象コレクション。空の場合はアクティブなシーンコレクション
Side length of the cube or plane|立方体或平面的边长|立方體或平面的邊長|立方体または平面の辺の長さ
Primitive radius, or the major radius of a torus|基本体半径或环体主半径|基本體半徑或環體主半徑|プリミティブの半径、またはトーラスの主半径
Radius of the cone top; zero creates a pointed cone|锥体顶部半径；零表示尖锥|錐體頂部半徑；零表示尖錐|円錐の上面半径。ゼロで尖った円錐になります
Radius of the torus tube|环体管截面半径|環體管截面半徑|トーラスの断面半径
Height of the cylinder or cone|柱体或锥体的高度|柱體或錐體的高度|円柱または円錐の高さ
Number of segments around the primitive|基本体圆周分段数|基本體圓周分段數|プリミティブの円周方向のセグメント数
Number of sphere rings or torus tube segments|球体环数或环体管截面分段数|球體環數或環體管截面分段數|球のリング数、またはトーラス断面のセグメント数
Icosphere subdivision level|棱角球细分级别|稜角球細分層級|ICO 球の細分化レベル
World-space location of the primitive|基本体的世界坐标位置|基本體的世界座標位置|プリミティブのワールド座標での位置
World-space Euler rotation of the primitive|基本体的世界坐标欧拉旋转|基本體的世界座標尤拉旋轉|プリミティブのワールド座標でのオイラー回転
Scale of the primitive|基本体缩放比例|基本體縮放比例|プリミティブのスケール
Objects resulting from joining or separating meshes|合并或分离网格后的物体|合併或分離網格後的物件|メッシュ統合または分離後のオブジェクト
Mesh editing operation to apply to the target objects|要应用到目标物体的网格操作|要套用至目標物件的網格操作|対象オブジェクトに適用するメッシュ操作
Target objects; empty uses selected objects|目标物体；为空时使用选中物体|目標物件；為空時使用選取物件|対象オブジェクト。空の場合は選択中のオブジェクト
Number of cuts inserted by Subdivide|细分操作插入的切割次数|細分操作插入的切割次數|細分化で挿入する分割数
Smoothing factor applied during subdivision|细分时应用的平滑系数|細分時套用的平滑係數|細分化時に適用するスムーズ係数
Maximum local-space distance for merging vertices|合并顶点的最大局部距离|合併頂點的最大區域距離|頂点をマージするローカル座標での最大距離
Recalculate normals to point inward|重新计算朝向内部的法线|重新計算朝向內部的法線|法線を内向きに再計算します
Maximum hole boundary sides; zero fills all holes|洞边界最大边数；零表示全部洞|孔洞邊界最大邊數；零表示全部孔洞|穴の境界の最大辺数。ゼロですべての穴を対象にします
UV projection, packing, or UV map operation|UV 投射、打包或图层管理操作|UV 投射、封裝或圖層管理操作|UV の投影、パック、マップ管理の操作
Target mesh objects; empty uses selected objects|目标网格；为空时使用选中物体|目標網格；為空時使用選取物件|対象メッシュ。空の場合は選択中のオブジェクト
Maximum projection angle in radians for Smart UV Project|智能 UV 投射的最大角度，单位弧度|智慧 UV 投射的最大角度，單位弧度|スマート UV 投影の最大角度。ラジアン単位
Space between projected UV islands|投射后 UV 岛之间的距离|投射後 UV 島之間的距離|投影した UV アイランド間の余白
Space between packed UV islands|打包后 UV 岛之间的距离|封裝後 UV 島之間的距離|パックした UV アイランド間の余白
Allow UV islands to rotate while packing|打包时允许旋转 UV 岛|封裝時允許旋轉 UV 島|パック時に UV アイランドの回転を許可します
UV map name to create or remove|要创建或删除的 UV 层名称|要建立或刪除的 UV 層名稱|作成または削除する UV マップ名
How to place the object origin or geometry|物体原点或几何体的放置方式|物件原點或幾何體的放置方式|オブジェクト原点またはジオメトリの配置方法
Number of datablocks, objects, or resources processed|处理的数据块、物体或资源数量|處理的資料區塊、物件或資源數量|処理したデータ、オブジェクト、リソースの数
Scene data or resource management operation|场景数据或资源管理操作|場景資料或資源管理操作|シーンデータまたはリソースの管理操作
Datablock type to purge when unused|清理未使用数据的数据块类型|清理未使用資料的資料區塊類型|未使用時に削除するデータ型
Objects whose data or materials should become independent|需要将数据或材质独立化的物体|需要將資料或材質獨立化的物件|データやマテリアルを独立させるオブジェクト
Make shared object data independent|使共享物体数据独立|使共用物件資料獨立|共有オブジェクトデータを独立させます
Make shared material datablocks independent|使共享材质数据独立|使共用材質資料獨立|共有マテリアルデータを独立させます
Create a mesh primitive with direct size, segmentation, and transform controls|直接设置尺寸、分段和变换来创建网格基本体|直接設定尺寸、分段與變換來建立網格基本體|サイズ、分割数、トランスフォームを直接指定してプリミティブを作成します
Edit target meshes with common modeling operations and automatic mode restoration|执行常用建模操作并自动恢复原模式|執行常用建模操作並自動還原原模式|一般的なモデリング操作を実行し、元のモードを自動復元します
Project, pack, and manage UV maps without configuring operator contexts|无需配置算子上下文即可投射、打包和管理 UV|無需設定運算子情境即可投射、封裝與管理 UV|オペレーターのコンテキスト設定なしで UV の投影、パック、管理を行います
Place object origins at geometry, bounds, bottom center, center of mass, or cursor|将物体原点放到几何、边界、底部中心、质心或游标|將物件原點放至幾何、邊界、底部中心、質心或游標|原点をジオメトリ、境界、底面中心、重心、カーソルに配置します
Clean unused data, make data single-user, and manage packed resources and paths|清理未使用数据、独立化数据并管理打包资源与路径|清理未使用資料、獨立化資料並管理封裝資源與路徑|未使用データの削除、データの独立化、リソースとパスの管理を行います
"""

ENTRIES = {}
for _row in _ROWS.strip().splitlines():
    _key, *_values = _row.split('|')
    ENTRIES[_key] = tuple(_values)
    if _key.upper() == _key:
        ENTRIES.setdefault(_key.replace('_', ' ').title(), tuple(_values))
for _key, _identifier in {
    'UV Sphere': 'UV_SPHERE', 'Ico Sphere': 'ICO_SPHERE', 'Smart UV Project': 'SMART_UV_PROJECT',
    'Reset UV': 'RESET_UV', 'Add UV Map': 'ADD_UV_MAP', 'Remove UV Map': 'REMOVE_UV_MAP',
    'Origin to Bounds Center': 'ORIGIN_TO_BOUNDS', 'Origin to Bottom Center': 'ORIGIN_TO_BOTTOM',
    'Origin to 3D Cursor': 'ORIGIN_TO_CURSOR',
}.items():
    ENTRIES[_key] = ENTRIES[_identifier]

ENTRIES.update({
    'Device': ('设备','裝置','デバイス'),
    'Performance': ('性能','效能','パフォーマンス'),
    'Post Processing': ('后期处理','後製處理','ポストプロセス'),
    'File Format': ('文件格式','檔案格式','ファイル形式'),
    'Files': ('文件','檔案','ファイル'),
    'Metadata': ('元数据','中繼資料','メタデータ'),
    'Render Options': ('渲染选项','算圖選項','レンダーオプション'),
    'Viewport Denoising': ('视口降噪','視埠降噪','ビューポートのデノイズ'),
    'Render Denoising': ('渲染降噪','算圖降噪','レンダーのデノイズ'),
    'Custom Profile': ('自定义轮廓','自訂輪廓','カスタム断面'),
    'Images': ('图像列表','影像清單','画像リスト'),
    'Repeat Loop Body until the Break execution input is triggered, then continue via Completed': ('重复执行循环体，触发 Break 执行输入后从 Completed 继续','重複執行迴圈本體，觸發 Break 執行輸入後從 Completed 繼續','Break 入力が実行されるまで繰り返し、Completed へ続行'),
})
