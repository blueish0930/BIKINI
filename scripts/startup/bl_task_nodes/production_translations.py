# SPDX-License-Identifier: GPL-2.0-or-later

"""Interface translations for the production Task nodes."""

_ROWS = """
Bake|烘焙|烘焙|ベイク
Bake Geometry Nodes|烘焙几何节点|烘焙幾何節點|ジオメトリノードをベイク
Bake Physics|烘焙物理模拟|烘焙物理模擬|物理演算をベイク
Bake Animation|烘焙动画|烘焙動畫|アニメーションをベイク
Set Timeline|设置时间轴|設定時間軸|タイムラインを設定
Keyframe|关键帧|關鍵影格|キーフレーム
Action / NLA|动作与非线性动画|動作與非線性動畫|アクションと NLA
Modify Constraints|修改约束|修改約束|コンストレイントを変更
Constraint|约束|約束|コンストレイント
Constraint Type|约束类型|約束類型|コンストレイントタイプ
Armature Pose|骨架姿态|骨架姿態|アーマチュアのポーズ
Bind / Weight|绑定与权重|綁定與權重|バインドとウェイト
Scene & View Layer|场景与视图层|場景與視圖層|シーンとビューレイヤー
Manage Asset|管理资产|管理資產|アセットを管理
Manage Image|管理图像|管理影像|画像を管理
Run Compositor|运行合成器|執行合成器|コンポジターを実行
Encode Video|编码视频|編碼影片|動画をエンコード
Bake Target|烘焙目标|烘焙目標|ベイク対象
Bake Storage|烘焙存储|烘焙儲存|ベイクの保存先
Inherit|继承|繼承|継承
Disk|磁盘|磁碟|ディスク
Packed|打包到工程|打包到專案|Blend ファイルにパック
Bake Directory|烘焙目录|烘焙目錄|ベイクディレクトリ
Baked Count|烘焙数量|烘焙數量|ベイク数
Processed Cache Count|处理的缓存数|處理的快取數|処理したキャッシュ数
Datablock|数据块|資料區塊|データブロック
Asset Datablock|资产数据块|資產資料區塊|アセットデータブロック
Enable Compositing|启用合成|啟用合成|コンポジットを有効化
Effect Name|效果名称|效果名稱|エフェクト名
Compositor Group|合成节点组|合成節點群組|コンポジターノードグループ
Add Effect|添加效果|新增效果|エフェクトを追加
Configure Effect|配置效果|設定效果|エフェクトを設定
Remove Effect|移除效果|移除效果|エフェクトを削除
Enable for Render|用于渲染|用於算圖|レンダーで使用
Enable for Preview|用于预览|用於預覽|プレビューで使用
Physics Type|物理类型|物理類型|物理演算タイプ
Fluid Stage|流体阶段|流體階段|流体のステージ
Bake Data|烘焙数据|烘焙資料|ベイクデータ
Visual Keying|可视插帧|視覺插影格|ビジュアルキー
Clear Constraints|清除约束|清除約束|コンストレイントをクリア
Clear Parents|清除父级|清除父級|親をクリア
Overwrite Current Action|覆盖当前动作|覆寫目前動作|現在のアクションを上書き
Clean Curves|清理曲线|清理曲線|カーブをクリーンアップ
Override Frame Range|覆盖帧范围|覆寫影格範圍|フレーム範囲を上書き
Set Frame|设置当前帧|設定目前影格|フレームを設定
Set Frame Range|设置帧范围|設定影格範圍|フレーム範囲を設定
Set FPS|设置帧率|設定影格率|フレームレートを設定
Action Name|动作名称|動作名稱|アクション名
Track Name|轨道名称|軌道名稱|トラック名
Key Name|形态键名称|形態鍵名稱|シェイプキー名
Bone Name|骨骼名称|骨骼名稱|ボーン名
Bone Pattern|骨骼匹配模式|骨骼比對模式|ボーン名パターン
Constraint Name|约束名称|約束名稱|コンストレイント名
Bind Mode|绑定模式|綁定模式|バインドモード
Source Object|源物体|來源物件|ソースオブジェクト
Create If Missing|不存在时创建|不存在時建立|なければ作成
View Layer Name|视图层名称|視圖層名稱|ビューレイヤー名
World Name|世界环境名称|世界環境名稱|ワールド名
Preview Image Path|预览图像路径|預覽影像路徑|プレビュー画像パス
Catalog UUID|目录 UUID|目錄 UUID|カタログ UUID
Relink Image|重新关联图像|重新連結影像|画像を再リンク
Processed Count|处理数量|處理數量|処理数
Image Directory|图像目录|影像目錄|画像ディレクトリ
File Pattern|文件匹配模式|檔案比對模式|ファイルパターン
Audio File|音频文件|音訊檔案|音声ファイル
Frame Count|帧数|影格數|フレーム数
Author|作者|作者|作者
Codec|编码器|編碼器|コーデック
Cryptomatte Material|材质 Cryptomatte|材質 Cryptomatte|マテリアル Cryptomatte
Cryptomatte Object|物体 Cryptomatte|物件 Cryptomatte|オブジェクト Cryptomatte
Current Frame|当前帧|目前影格|現在のフレーム
Denoising Data|降噪数据|降噪資料|ノイズ除去データ
Description|描述|描述|説明
Enabled|启用|啟用|有効
Exclude|排除|排除|除外
FPS|帧率|影格率|フレームレート
Frame Step|帧步长|影格步長|フレーム間隔
Height|高度|高度|高さ
Holdout|遮罩|遮罩|ホールドアウト
Indirect Only|仅间接光|僅間接光|間接光のみ
Influence|影响度|影響度|影響
Interpolation|插值|插值|補間
Limit|上限|上限|上限
Mapping|映射|對映|マッピング
Mist|雾场|霧場|ミスト
Mute|静音|靜音|ミュート
Output Directory|输出目录|輸出目錄|出力ディレクトリ
Owner|所有者|擁有者|所有者
Quality|质量|品質|品質
Reset Location|重置位置|重設位置|位置をリセット
Reset Rotation|重置旋转|重設旋轉|回転をリセット
Reset Scale|重置缩放|重設縮放|スケールをリセット
Scope|范围|範圍|範囲
Subframe|子帧|子影格|サブフレーム
Tags|标签|標籤|タグ
Target Name|目标名称|目標名稱|対象名
Threshold|阈值|閾值|しきい値
Use Nodes|使用节点|使用節點|ノードを使用
Width|宽度|寬度|幅
Write Still|保存静帧|儲存靜態影格|静止画を書き出す
Delete Bake|删除烘焙|刪除烘焙|ベイクを削除
Free Bake|释放烘焙|釋放烘焙|ベイクを解放
All in Modifier|修改器内全部|修改器內全部|モディファイアー内のすべて
By Node Name|按节点名称|依節點名稱|ノード名で指定
Bake All Dynamics|烘焙全部物理|烘焙全部物理|物理演算をすべてベイク
Free All Dynamics|清除全部物理缓存|清除全部物理快取|物理キャッシュをすべて解放
Cloth|布料|布料|クロス
Soft Body|软体|軟體|ソフトボディ
Fluid|流体|流體|流体
Dynamic Paint|动态绘制|動態繪製|ダイナミックペイント
Particles|粒子|粒子|パーティクル
Rigid Body World|刚体世界|剛體世界|剛体ワールド
Location, Rotation & Scale|位置、旋转与缩放|位置、旋轉與縮放|位置・回転・スケール
Assign Action|指定动作|指定動作|アクションを割り当て
Clear Action|清除动作|清除動作|アクションをクリア
Duplicate Action|复制动作|複製動作|アクションを複製
Push Down to NLA|下推到 NLA|下推至 NLA|NLA にプッシュダウン
Clear NLA Tracks|清除 NLA 轨道|清除 NLA 軌道|NLA トラックをクリア
Set Track Mute|设置轨道静音|設定軌道靜音|トラックのミュートを設定
New From Mix|从混合新建|從混合建立|ミックスから新規作成
Pose Bone|姿态骨骼|姿態骨骼|ポーズボーン
Reset Transforms|重置变换|重設變換|トランスフォームをリセット
Set Pose Position|切换到姿态位置|切換至姿態位置|ポーズ位置に設定
Set Rest Position|切换到静置位置|切換至靜置位置|レスト位置に設定
Apply as Rest Pose|应用为静置姿态|套用為靜置姿態|レストポーズとして適用
Bind Armature|绑定骨架|綁定骨架|アーマチュアにバインド
Transfer Weights|传递权重|轉移權重|ウェイトを転送
Normalize All|全部归一化|全部正規化|すべて正規化
Clean Weights|清理权重|清理權重|ウェイトをクリーンアップ
Limit Total|限制权重数量|限制權重數量|ウェイト数を制限
Automatic Weights|自动权重|自動權重|自動のウェイト
Empty Groups|空顶点组|空頂點群組|空の頂点グループ
Envelope Weights|包络权重|包絡權重|エンベロープウェイト
Nearest Face Interpolated|最近面插值|最近面插值|最近接面補間
Switch Scene|切换场景|切換場景|シーンを切り替え
Set View Layer|设置视图层|設定視圖層|ビューレイヤーを設定
Set Camera|设置摄像机|設定攝影機|カメラを設定
Set World|设置世界环境|設定世界環境|ワールドを設定
Collection Layer Visibility|集合在视图层中的可见性|集合在視圖層中的可見度|レイヤーコレクションの表示
Set Render Passes|设置渲染通道|設定算圖通道|レンダーパスを設定
Set Metadata|设置元数据|設定中繼資料|メタデータを設定
Mark Asset|标记为资产|標記為資產|アセットとしてマーク
Clear Asset|清除资产标记|清除資產標記|アセットマークをクリア
Generate Preview|生成预览|產生預覽|プレビューを生成
Load Preview|加载预览|載入預覽|プレビューを読み込み
Convert Format|转换格式|轉換格式|形式を変換
Single Image|单张图像|單張影像|単一画像
All Images|全部图像|全部影像|すべての画像
Render Composite|渲染合成结果|算圖合成結果|コンポジットをレンダー
Enable or Disable|启用或禁用|啟用或停用|有効・無効
Clear Empty Fields|清空留空的字段|清空留空的欄位|空欄の項目をクリア
Perceptually Lossless|感知无损|感知無損|知覚的可逆
Apply All|应用全部|套用全部|すべて適用
Bezier|贝塞尔|貝茲|ベジェ
Clear All|清除全部|清除全部|すべてクリア
Constant|常量|常數|一定
Data|数据|資料|データ
High|高|高|高
Insert|插入|插入|挿入
Linear|线性|線性|リニア
Lossless|无损|無損|可逆
Medium|中|中|中
Nearest|最近|最近|最近接
Pack|打包|打包|パック
Pose|姿态|姿態|ポーズ
Reload|重新加载|重新載入|再読み込み
Resize|调整尺寸|調整尺寸|リサイズ
Set Value|设置数值|設定數值|値を設定
Topology|拓扑|拓撲|トポロジー
Unpack|解包|解包|パックを解除
"""

_HELP = """
Clear existing metadata for fields left empty; otherwise keep their values.|清空未填写字段的原有元数据。关闭时保留这些字段的原值。|清空未填寫欄位的原有中繼資料。關閉時保留這些欄位的原值。|空欄にした項目の既存のメタデータを削除します。オフでは現在の値を保持します。
Generate the selected simulation caches.|生成选定的模拟缓存。|產生選定的模擬快取。|選択したシミュレーションキャッシュを生成します。
Remove the selected Geometry Nodes bake.|删除所选几何节点烘焙缓存。|刪除所選幾何節點烘焙快取。|選択したジオメトリノードのベイクを削除します。
Process every bake entry in the chosen modifier.|处理所选修改器中的全部烘焙条目。|處理所選修改器中的全部烘焙項目。|指定したモディファイアー内の全ベイクを処理します。
Process bake entries matching the given node name.|处理与指定节点名匹配的烘焙条目。|處理與指定節點名稱相符的烘焙項目。|指定したノード名に一致するベイクを処理します。
Release the bake on the selected physics cache.|释放所选物理缓存的烘焙状态。|釋放所選物理快取的烘焙狀態。|選択した物理キャッシュのベイクを解放します。
Bake the scene's point caches, including the rigid body world.|烘焙场景中的点缓存，包括刚体世界。|烘焙場景中的點快取，包括剛體世界。|剛体ワールドを含むシーンのポイントキャッシュをベイクします。
Release scene-wide physics bakes.|释放场景范围内的物理烘焙。|釋放場景範圍內的物理烘焙。|シーン全体の物理ベイクを解放します。
Detect simulation types on the target objects.|自动检测目标物体上的模拟类型。|自動偵測目標物件上的模擬類型。|対象オブジェクトのシミュレーションの種類を検出します。
Use cloth modifier caches.|处理布料修改器缓存。|處理布料修改器快取。|クロスモディファイアーのキャッシュを処理します。
Use soft body modifier caches.|处理软体修改器缓存。|處理軟體修改器快取。|ソフトボディのキャッシュを処理します。
Use fluid domain caches.|处理流体域缓存。|處理流體域快取。|流体ドメインのキャッシュを処理します。
Use dynamic paint canvas caches.|处理动态绘制画布的缓存。|處理動態繪製畫布的快取。|ダイナミックペイントのキャンバスを処理します。
Process particle simulation data.|处理粒子模拟数据。|處理粒子模擬資料。|パーティクルのシミュレーションデータを処理します。
Use the current scene's rigid body world cache.|处理当前场景的刚体世界缓存。|處理目前場景的剛體世界快取。|現在のシーンの剛体ワールドを処理します。
Run the fluid operation for all stages.|对流体的全部阶段执行操作。|對流體的全部階段執行操作。|流体の全ステージを処理します。
Process the base fluid simulation data.|处理基础流体模拟数据。|處理基礎流體模擬資料。|流体の基本シミュレーションデータを処理します。
Process the gas simulation's noise cache.|处理气体模拟的噪波缓存。|處理氣體模擬的雜訊快取。|気体シミュレーションのノイズを処理します。
Process the liquid surface mesh cache.|处理液体表面网格缓存。|處理液體表面網格快取。|液体の表面メッシュキャッシュを処理します。
Use object-level data.|使用物体级数据。|使用物件層級資料。|オブジェクト単位のデータを使います。
Bake the evaluated pose of armature bones.|烘焙求值后的骨骼姿态。|烘焙求值後的骨骼姿態。|アーマチュアの評価済みポーズをベイクします。
Insert keys at the specified frame.|在指定帧插入关键帧。|在指定影格插入關鍵影格。|指定フレームにキーを挿入します。
Delete matching keys at the specified frame.|删除指定帧上匹配的关键帧。|刪除指定影格上相符的關鍵影格。|指定フレームの該当キーを削除します。
Clear all entries of the kind handled by this node.|清除此节点所管理类型的全部条目。|清除此節點所管理類型的全部項目。|このノードが扱う種類の項目をすべてクリアします。
Use the location channels.|选择位置通道。|選擇位置通道。|位置チャンネルを対象にします。
Use the active rotation representation.|使用当前旋转模式的通道。|使用目前旋轉模式的通道。|現在の回転表現のチャンネルを使います。
Use the scale channels.|选择缩放通道。|選擇縮放通道。|スケールチャンネルを対象にします。
Use all transform channels together.|同时处理全部变换通道。|同時處理全部變換通道。|変換チャンネルをまとめて対象にします。
Use the named RNA property and optional array index.|使用指定的 RNA 属性及可选数组索引。|使用指定的 RNA 屬性及選用陣列索引。|指定の RNA プロパティと任意の配列インデックスを使います。
Leave keyframe interpolation unchanged.|沿用关键帧的插值方式。|沿用關鍵影格的插值方式。|キーの補間方法を変更しません。
Use Bezier handles to shape interpolation.|用贝塞尔控制柄塑造过渡曲线。|用貝茲控制柄塑造過渡曲線。|ベジェハンドルで補間を調整します。
Interpolate at a constant rate between keys.|以恒定速率在关键帧之间过渡。|以固定速率在關鍵影格之間過渡。|キー間を一定の割合で補間します。
Hold each key's value until the next key.|保持每个关键帧的值直到下一个关键帧。|保持每個關鍵影格的值直到下一個關鍵影格。|次のキーまで前のキーの値を保持します。
Make an existing action active.|将已有动作指定为活动动作。|將既有動作指定為作用中動作。|既存のアクションをアクティブにします。
Unlink the active action from each object.|解除各物体与活动动作的关联。|解除各物件與作用中動作的連結。|各オブジェクトからアクティブなアクションを解除します。
Copy the active action and assign the copy.|复制活动动作并指定副本。|複製作用中動作並指派副本。|アクティブなアクションを複製し、その複製を割り当てます。
Move the active action into an NLA strip.|将活动动作下推到 NLA 片段。|將作用中動作下推至 NLA 片段。|アクティブなアクションを NLA ストリップへ移します。
Remove all NLA tracks from the target objects.|移除目标物体上的全部 NLA 轨道。|移除目標物件上的全部 NLA 軌道。|対象オブジェクトの NLA トラックをすべて削除します。
Mute or unmute the named NLA track.|静音或取消静音指定的 NLA 轨道。|靜音或取消靜音指定的 NLA 軌道。|指定した NLA トラックのミュートを切り替えます。
Change the named shape key's influence.|修改指定形态键的影响值。|修改指定形態鍵的影響值。|指定のシェイプキーの影響度を変更します。
Create a new entry with the supplied settings.|以指定设置创建一个新条目。|以指定設定建立新項目。|指定した設定で新しい項目を作成します。
Create a shape key from the current mixed shape.|从当前混合形状新建形态键。|從目前混合形狀建立形態鍵。|現在のミックス形状からシェイプキーを作成します。
Remove the named entry.|移除指定名称的条目。|移除指定名稱的項目。|指定した名前の項目を削除します。
Apply the current shape mix and remove all shape keys.|应用当前混合形状并移除全部形态键。|套用目前混合形狀並移除全部形態鍵。|現在のミックスを適用し、すべてのシェイプキーを削除します。
Operate on a named pose bone.|操作指定名称的姿态骨骼。|操作指定名稱的姿態骨骼。|指定したポーズボーンを操作します。
Change the existing constraint's parameters.|修改已有约束的参数。|修改既有約束的參數。|既存のコンストレイントの設定を変更します。
Apply the evaluated constraint to its owner.|将求值后的约束应用到其所属物体或骨骼。|將求值後的約束套用至其擁有者。|評価済みのコンストレイントを所有者に適用します。
Reset selected local transform components of matching bones.|重置匹配骨骼所选的局部变换分量。|重設相符骨骼所選的局部變換分量。|一致するボーンの選択したローカル変換成分をリセットします。
Evaluate the armature in pose position.|让骨架以姿态位置求值。|讓骨架以姿態位置求值。|ポーズ位置でアーマチュアを評価します。
Evaluate the armature in rest position.|让骨架以静置位置求值。|讓骨架以靜置位置求值。|レスト位置でアーマチュアを評価します。
Use the current pose as the new rest pose.|将当前姿态设为新的静置姿态。|將目前姿態設為新的靜置姿態。|現在のポーズを新しいレストポーズにします。
Bind the target meshes to the specified armature.|将目标网格绑定到指定骨架。|將目標網格綁定至指定骨架。|対象のメッシュを指定したアーマチュアにバインドします。
Copy vertex weights from the source mesh.|从源网格传递顶点权重。|從來源網格轉移頂點權重。|ソースメッシュから頂点ウェイトを転送します。
Normalize the target vertex weights.|归一化目标顶点权重。|正規化目標頂點權重。|対象の頂点ウェイトを正規化します。
Remove weights below the threshold.|移除低于阈值的权重。|移除低於閾值的權重。|しきい値未満のウェイトを削除します。
Limit the number of influences per vertex.|限制每个顶点的权重影响数。|限制每個頂點的權重影響數。|頂点ごとの影響数を制限します。
Calculate initial weights automatically.|自动计算初始权重。|自動計算初始權重。|初期ウェイトを自動計算します。
Create named vertex groups without filling weights.|创建命名顶点组，权重留空。|建立命名頂點群組，權重留空。|ウェイトを設定せず、名前付き頂点グループを作成します。
Initialize weights from bone envelopes.|根据骨骼包络初始化权重。|根據骨骼包絡初始化權重。|ボーンエンベロープからウェイトを初期化します。
Map each target vertex to the nearest source vertex.|将目标顶点映射到最近的源顶点。|將目標頂點對映至最近的來源頂點。|対象頂点を最も近いソース頂点に対応させます。
Interpolate source weights on the closest face.|在最近的源网格面上插值权重。|在最近的來源網格面上插值權重。|最も近いソース面からウェイトを補間します。
Match vertices by topology and order.|按拓扑和顺序匹配顶点。|依拓撲與順序比對頂點。|トポロジーと順序で頂点を対応させます。
Make another scene current for the following task nodes.|切换场景，供后续任务节点使用。|切換場景，供後續任務節點使用。|後続のタスクノードで使用するシーンを切り替えます。
Select the active view layer in the current scene.|在当前场景中选择活动视图层。|在目前場景中選擇作用中的視圖層。|現在のシーンでアクティブなビューレイヤーを選びます。
Change the current scene's render camera.|更改当前场景的渲染相机。|更改目前場景的算圖攝影機。|現在のシーンのレンダーカメラを変更します。
Assign or unlink the current scene's world.|指定或解除当前场景的世界环境。|指派或解除目前場景的世界環境。|現在のシーンのワールドを設定または解除します。
Change collection visibility settings for the chosen view layer.|更改所选视图层中的集合可见性设置。|更改所選視圖層中的集合可見性設定。|指定したビューレイヤーでコレクションの表示設定を変更します。
Set which render passes the view layer produces.|设置视图层输出的渲染通道。|設定視圖層輸出的算圖通道。|ビューレイヤーが出力するレンダーパスを設定します。
Use the supplied collection as the asset target.|以指定集合为资产目标。|以指定集合為資產目標。|指定したコレクションをアセット操作の対象にします。
Use the supplied material as the asset target.|以指定材质为资产目标。|以指定材質為資產目標。|指定したマテリアルをアセット操作の対象にします。
Use the named action as the asset target.|以指定名称的动作为资产目标。|以指定名稱的動作為資產目標。|指定したアクションをアセット操作の対象にします。
Mark the target datablock as an asset.|将目标数据块标记为资产。|將目標資料區塊標記為資產。|対象のデータブロックをアセットにします。
Remove the target's asset status and metadata.|移除目标的资产标记及元数据。|移除目標的資產標記及中繼資料。|対象のアセット指定とメタデータを削除します。
Update the asset metadata. Empty fields are preserved by default.|更新资产元数据，默认保留未填写的字段。|更新資產中繼資料，預設保留未填寫的欄位。|アセットのメタデータを更新します。空欄の値は既定で保持します。
Generate a preview for the asset.|生成资产预览。|產生資產預覽。|アセットのプレビューを生成します。
Use an image on disk as the asset preview.|使用磁盘图像作为资产预览。|使用磁碟影像作為資產預覽。|ディスク上の画像をアセットのプレビューにします。
Read the source image from disk again.|重新从磁盘读取源图像。|重新從磁碟讀取來源影像。|ディスクから元の画像を再読み込みします。
Change the image's pixel dimensions.|更改图像像素尺寸。|更改影像像素尺寸。|画像のピクセル寸法を変更します。
Write the image in a different file format.|以另一种文件格式写出图像。|以另一種檔案格式寫出影像。|別の形式で画像を書き出します。
Process just the supplied image.|只处理指定图像。|只處理指定影像。|指定した画像のみを処理します。
Process all eligible image datablocks.|处理全部符合条件的图像数据块。|處理全部符合條件的影像資料區塊。|対象となるすべての画像データブロックを処理します。
Write a losslessly compressed PNG image.|写出无损压缩的 PNG 图像。|寫出無損壓縮的 PNG 影像。|可逆圧縮の PNG 画像を書き出します。
Write a high dynamic range OpenEXR image.|写出高动态范围 OpenEXR 图像。|寫出高動態範圍 OpenEXR 影像。|高ダイナミックレンジの OpenEXR 画像を書き出します。
Write a compressed JPEG image.|写出压缩的 JPEG 图像。|寫出壓縮的 JPEG 影像。|圧縮した JPEG 画像を書き出します。
Write a WebP image.|写出 WebP 图像。|寫出 WebP 影像。|WebP 画像を書き出します。
Write a TIFF image.|写出 TIFF 图像。|寫出 TIFF 影像。|TIFF 画像を書き出します。
Toggle the scene compositor for rendering.|切换渲染时的场景合成状态。|切換算圖時的場景合成狀態。|レンダー時のシーンコンポジットの有効状態を切り替えます。
Write an MPEG-4 container, usually using the .mp4 extension.|写出 MPEG-4 容器，通常使用 .mp4 扩展名。|寫出 MPEG-4 容器，通常使用 .mp4 副檔名。|通常 .mp4 拡張子を使用する MPEG-4 コンテナーを書き出します。
Write a QuickTime container, usually using the .mov extension.|写出 QuickTime 容器，通常使用 .mov 扩展名。|寫出 QuickTime 容器，通常使用 .mov 副檔名。|通常 .mov 拡張子を使用する QuickTime コンテナーを書き出します。
Write a Matroska container, usually using the .mkv extension.|写出 Matroska 容器，通常使用 .mkv 扩展名。|寫出 Matroska 容器，通常使用 .mkv 副檔名。|通常 .mkv 拡張子を使用する Matroska コンテナーを書き出します。
Encode video with H.264.|使用 H.264 编码视频。|使用 H.264 編碼影片。|H.264 で動画をエンコードします。
Encode video with ProRes in a QuickTime container.|在 QuickTime 容器中使用 ProRes 编码。|在 QuickTime 容器中使用 ProRes 編碼。|QuickTime コンテナー内で ProRes を使用します。
Encode VP9 video in a Matroska container.|在 Matroska 容器中使用 VP9 编码。|在 Matroska 容器中使用 VP9 編碼。|Matroska コンテナー内で VP9 を使用します。
Use high encoding quality.|使用高编码质量。|使用高編碼品質。|高いエンコード品質を使用します。
Balance encoding quality and file size.|平衡编码质量和文件大小。|平衡編碼品質和檔案大小。|エンコード品質とファイルサイズのバランスを取ります。
Use compression intended to appear visually lossless.|使用视觉上近似无损的压缩。|使用視覺上近似無損的壓縮。|見た目の劣化を抑える圧縮設定を使います。
Use lossless encoding where supported.|编码器支持时使用无损编码。|編碼器支援時使用無損編碼。|対応する場合は可逆圧縮を使用します。
Embed the image file in the blend file.|将图像文件内嵌至工程。|將影像檔案內嵌至專案。|画像ファイルを blend ファイルに埋め込みます。
Extract the embedded image to disk.|将内嵌图像解包到磁盘。|將內嵌影像解包至磁碟。|埋め込んだ画像をディスクに展開します。
Configure typed settings for modifiers, constraints, operators, import, export, rendering, or baking.|配置修改器、约束、算子、导入、导出、渲染或烘焙所用的类型化设置。|設定修改器、約束、算子、匯入、匯出、算圖或烘焙所用的型別化設定。|モディファイアー、コンストレイント、オペレーター、入出力、レンダー、ベイクの型付き設定を構成します。
Bake or clear Geometry Nodes simulation and Bake node caches.|烘焙或清除几何节点模拟区和 Bake 节点的缓存。|烘焙或清除幾何節點模擬區與 Bake 節點的快取。|ジオメトリノードのシミュレーションやベイクノードのキャッシュを生成・削除します。
Bake or release physics caches for objects or the scene.|烘焙或释放物体或场景的物理缓存。|烘焙或釋放物件或場景的物理快取。|オブジェクトまたはシーンの物理キャッシュをベイク・解放します。
Convert evaluated object transforms or bone poses into keyframes.|将求值后的物体变换或骨骼姿态转成关键帧。|將求值後的物件變換或骨骼姿態轉成關鍵影格。|評価済みのオブジェクト変換やボーンのポーズをキーフレームに変換します。
Change the current frame, playback range, or frame rate of the scene.|设置场景当前帧、播放范围或帧率。|設定場景目前影格、播放範圍或影格率。|シーンの現在フレーム、再生範囲、フレームレートを変更します。
Insert or delete keyframes on object transforms or a named RNA property.|为物体变换或指定 RNA 属性插入或删除关键帧。|為物件變換或指定 RNA 屬性插入或刪除關鍵影格。|オブジェクト変換や指定した RNA プロパティのキーを挿入・削除します。
Assign and duplicate actions or manage their non-linear animation tracks.|指定或复制动作，并管理非线性动画轨道。|指定或複製動作，並管理非線性動畫軌道。|アクションの割り当てや複製、非線形アニメーションのトラック管理を行います。
Edit shape keys, set their influence, or apply the current mix to the mesh.|编辑形态键、设置影响值，或将当前混合应用到网格。|編輯形態鍵、設定影響值，或將目前混合套用至網格。|シェイプキーの編集、影響度の設定、現在のミックスのメッシュへの適用を行います。
Add, configure, apply, or remove object and pose bone constraints.|添加、配置、应用或移除物体和姿态骨骼上的约束。|新增、設定、套用或移除物件與姿態骨骼上的約束。|オブジェクトやポーズボーンのコンストレイントを追加・設定・適用・削除します。
Reset bone transforms or switch between the pose and rest positions.|重置骨骼变换，或切换姿态与静置位置。|重設骨骼變換，或切換姿態與靜置位置。|ボーンの変換をリセットし、ポーズ位置とレスト位置を切り替えます。
Bind meshes to an armature or transfer and clean vertex-group weights.|将网格绑定到骨架，或传递、清理顶点组权重。|將網格綁定至骨架，或轉移、清理頂點群組權重。|メッシュのアーマチュアへのバインドや、頂点グループのウェイト転送・整理を行います。
Switch scenes and view layers or configure cameras, visibility, and render passes.|切换场景和视图层，或设置相机、可见性和渲染通道。|切換場景與視圖層，或設定攝影機、可見性與算圖通道。|シーンやビューレイヤーの切り替え、カメラ、表示、レンダーパスの設定を行います。
Mark local datablocks as assets and edit their metadata or previews.|将本地数据块标记为资产，并编辑元数据或预览图。|將本地資料區塊標記為資產，並編輯中繼資料或預覽圖。|ローカルデータブロックをアセットにし、メタデータやプレビューを編集します。
Reload, pack, resize, or convert a single image or all images in the file.|重新加载、打包、缩放或转换单张图像或工程内的全部图像。|重新載入、打包、縮放或轉換單張影像或專案內的全部影像。|単一画像またはファイル内の全画像を再読み込み・パック・リサイズ・変換します。
Edit the scene compositor effect stack or render through its enabled effects.|编辑场景合成效果堆栈，或使用其中启用的效果渲染。|編輯場景合成效果堆疊，或使用其中啟用的效果算圖。|シーンのコンポジットエフェクトスタックを編集し、有効なエフェクトを通してレンダーします。
Encode an image sequence and optional audio into a video file.|将图像序列及可选音频编码为视频文件。|將影像序列及選用音訊編碼為影片檔案。|画像シーケンスと任意の音声を動画ファイルにエンコードします。
Run this node when execution reaches this input.|执行流到达此接口时运行节点。|執行流程到達此接點時執行節點。|実行フローがこの入力に到達するとノードを実行します。
Continue execution after this node finishes successfully.|节点成功完成后继续执行。|節點成功完成後繼續執行。|ノードが正常に完了したら実行を続けます。
Choose what this node does. The available parameters depend on the operation.|选择节点要执行的操作，可用参数随操作变化。|選擇節點要執行的操作，可用參數隨操作變更。|ノードの操作を選びます。使用できるパラメーターは操作によって変わります。
Objects that the operation affects.|此操作作用于这些物体。|此操作作用於這些物件。|操作の対象となるオブジェクトです。
Geometry Nodes modifier name. Leave empty to process all matching modifiers.|几何节点修改器名。留空时处理所有匹配的修改器。|幾何節點修改器名稱。留空時處理所有相符的修改器。|ジオメトリノードモディファイアー名です。空欄では一致するすべてが対象です。
Process all bake entries in the modifier or select one by node name.|处理修改器内的全部烘焙条目，或按节点名指定一项。|處理修改器內的全部烘焙項目，或依節點名稱指定一項。|モディファイアー内の全ベイク、またはノード名で指定したベイクを処理します。
Exact name of the Bake or Simulation Output node.|Bake 或模拟输出节点的准确名称。|Bake 或模擬輸出節點的完整名稱。|ベイクまたはシミュレーション出力ノードの正確な名前です。
Use the start and end values on this node for the bake.|使用此节点设定的起止帧烘焙。|使用此節點設定的起訖影格烘焙。|このノードの開始・終了フレームを使用してベイクします。
First frame of the range, inclusive.|范围的起始帧，包含这一帧。|範圍的起始影格，包含此影格。|範囲の開始フレームです。このフレームを含みます。
Last frame of the range, inclusive.|范围的结束帧，包含这一帧。|範圍的結束影格，包含此影格。|範囲の終了フレームです。このフレームを含みます。
Choose disk files, embedded cache, or the existing bake settings.|选择写入磁盘、内嵌缓存或沿用已有烘焙设置。|選擇寫入磁碟、內嵌快取或沿用既有烘焙設定。|ディスクファイル、埋め込みキャッシュ、既存のベイク設定から選びます。
Folder for disk caches. Paths beginning with // are relative to the blend file.|磁盘缓存目录。以 // 开头的路径相对于当前工程。|磁碟快取目錄。以 // 開頭的路徑相對於目前專案。|ディスクキャッシュのフォルダーです。// で始まるパスは blend ファイルからの相対パスです。
Number of cache entries processed. One cache baked across three frames counts as one.|处理的缓存条目数。一个缓存烘焙三帧仍计为一条。|處理的快取項目數。一個快取烘焙三個影格仍計為一項。|処理したキャッシュ数です。1つのキャッシュを3フレームベイクしても1件です。
Limit the operation to a simulation type, or detect matching simulations automatically.|按物理类型筛选，或自动查找适用的模拟。|依物理類型篩選，或自動尋找適用的模擬。|物理演算の種類を指定します。自動では対象の演算を検出します。
Select which part of the fluid cache to bake or free.|选择要烘焙或释放的流体缓存阶段。|選擇要烘焙或釋放的流體快取階段。|ベイクまたは解放する流体キャッシュのステージを選びます。
Choose object transforms or the armature pose as the animation source.|选择将物体变换或骨架姿态作为动画来源。|選擇將物件變換或骨架姿態作為動畫來源。|オブジェクト変換またはアーマチュアのポーズをアニメーションの元にします。
Interval between sampled frames. A value of 1 uses every frame.|采样帧之间的间隔。设为 1 时使用每一帧。|取樣影格之間的間隔。設為 1 時使用每個影格。|サンプリングするフレーム間隔です。1 で全フレームを使用します。
Key the final evaluated transforms, including constraints.|对求值后的最终变换插帧，包含约束的影响。|對求值後的最終變換插入關鍵影格，包含約束的影響。|コンストレイントを含む最終評価済みの変換にキーを設定します。
Remove constraints once their motion has been baked.|运动烘焙完成后移除约束。|運動烘焙完成後移除約束。|動きのベイク後にコンストレイントを削除します。
Clear object parenting after baking transforms.|烘焙变换后清除物体的父子关系。|烘焙變換後清除物件的父子關係。|変換のベイク後にオブジェクトの親子関係を解除します。
Store baked keys in the active action instead of creating a new action.|将烘焙关键帧写入当前动作，关闭时新建动作。|將烘焙關鍵影格寫入目前動作，關閉時建立動作。|オンで現在のアクションに書き込み、オフで新規アクションを作成します。
Remove redundant keys from the baked animation curves.|移除烘焙动画曲线中冗余的关键帧。|移除烘焙動畫曲線中多餘的關鍵影格。|ベイクしたアニメーションカーブから不要なキーを取り除きます。
Move the scene to the specified frame and subframe.|将场景移到指定帧和子帧。|將場景移至指定影格與子影格。|シーンを指定のフレームとサブフレームに移動します。
Update the scene start, end, and frame step.|更新场景起始帧、结束帧和帧步长。|更新場景起始影格、結束影格與影格步長。|シーンの開始、終了、フレームステップを更新します。
Update how many frames the scene plays per second.|更新时间轴每秒播放的帧数。|更新時間軸每秒播放的影格數。|シーンの1秒あたりの再生フレーム数を更新します。
Frame position used by the operation.|该操作使用的帧位置。|此操作使用的影格位置。|操作で使用するフレーム位置です。
Frame at which to insert or delete keys. Fractional frames are supported.|插入或删除关键帧的位置，支持小数帧。|插入或刪除關鍵影格的位置，支援小數影格。|キーを挿入または削除するフレームです。小数フレームにも対応します。
Fractional offset from the whole frame, from 0 up to but excluding 1.|相对于整数帧的偏移量，范围为 0 到小于 1。|相對於整數影格的偏移量，範圍為 0 到小於 1。|整数フレームからの小数オフセットです。0 以上 1 未満です。
Frames played per second.|每秒播放的帧数。|每秒播放的影格數。|1秒あたりの再生フレーム数です。
Current whole frame after updating the scene.|更新后的当前整数帧。|更新後的目前整數影格。|更新後の現在の整数フレームです。
Choose the property or transform channels to key.|选择要插帧的属性或变换通道。|選擇要插入關鍵影格的屬性或變換通道。|キーを設定するプロパティまたは変換チャンネルを選びます。
RNA path to the animated property, such as location or rotation_euler.|动画属性的 RNA 路径，例如 location 或 rotation_euler。|動畫屬性的 RNA 路徑，例如 location 或 rotation_euler。|アニメーションするプロパティの RNA パスです。例は location や rotation_euler です。
Array element to key. Use -1 for all components.|要插帧的数组分量。使用 -1 时处理全部分量。|要插入關鍵影格的陣列分量。使用 -1 時處理全部分量。|キーを設定する配列要素です。-1 は全要素を指定します。
Interpolation assigned to the inserted keys.|分配给新插入关键帧的插值方式。|指定給新插入關鍵影格的插值方式。|挿入したキーに設定する補間方法です。
Name of the action to assign, or the name of the new duplicate.|要指定的动作名称，或复制得到的新动作名称。|要指定的動作名稱，或複製得到的新動作名稱。|割り当てるアクション名、または複製したアクションの名前です。
Name of the NLA track to create or edit.|要创建或编辑的 NLA 轨道名称。|要建立或編輯的 NLA 軌道名稱。|作成または編集する NLA トラックの名前です。
Exclude the track from animation evaluation when enabled.|开启后停用该轨道的动画求值。|啟用後停用該軌道的動畫求值。|オンにするとトラックをアニメーション評価から除外します。
Name of the shape key to edit or create.|要编辑或创建的形态键名称。|要編輯或建立的形態鍵名稱。|編集または作成するシェイプキー名です。
Influence of the selected shape key.|所选形态键的影响值。|所選形態鍵的影響值。|選択したシェイプキーの影響度です。
Insert a key for the new shape key value at the specified frame.|在指定帧为新的形态键数值插入关键帧。|在指定影格為新的形態鍵數值插入關鍵影格。|指定フレームで新しいシェイプキー値にキーを挿入します。
Frame at which to key the shape key value. Fractional frames are supported.|为形态键数值插帧的位置，支持小数帧。|為形態鍵數值插入關鍵影格的位置，支援小數影格。|シェイプキー値にキーを設定するフレームです。小数フレームにも対応します。
Apply the operation to the object or to a named pose bone.|选择操作物体自身或指定的姿态骨骼。|選擇操作物件本身或指定的姿態骨骼。|操作する対象をオブジェクトまたは指定のポーズボーンから選びます。
Exact name of the pose bone that owns the constraint.|拥有约束的姿态骨骼名称。|擁有約束的姿態骨骼名稱。|コンストレイントを持つポーズボーンの正確な名前です。
Name of the constraint to create or edit.|要创建或编辑的约束名称。|要建立或編輯的約束名稱。|作成または編集するコンストレイント名です。
Connect a Settings node in Constraint mode to specify the type and parameters.|连接处于约束模式的 Settings 节点，设置约束类型及参数。|連接處於約束模式的 Settings 節點，設定約束類型與參數。|コンストレイントモードの Settings ノードを接続し、種類と設定を指定します。
Amount of influence the constraint has on its owner.|约束对所属物体或骨骼的影响程度。|約束對所屬物件或骨骼的影響程度。|所有者に対するコンストレイントの影響度です。
Allow the constraint to affect the result.|允许约束影响求值结果。|允許約束影響求值結果。|コンストレイントを評価結果に反映します。
Filter bone names with a wildcard pattern such as hand_* .|用通配符筛选骨骼名，例如 hand_*。|用萬用字元篩選骨骼名稱，例如 hand_*。|hand_* のようなワイルドカードでボーン名を絞ります。
Reset matching bones to zero local translation.|将匹配骨骼的局部位移重置为零。|將相符骨骼的局部位移重設為零。|一致するボーンのローカル位置をゼロに戻します。
Reset the local rotation of matching bones.|重置匹配骨骼的局部旋转。|重設相符骨骼的局部旋轉。|一致するボーンのローカル回転をリセットします。
Reset the local scale of matching bones to one.|将匹配骨骼的局部缩放重置为 1。|將相符骨骼的局部縮放重設為 1。|一致するボーンのローカルスケールを 1 に戻します。
Armature to bind the target meshes to.|用于绑定目标网格的骨架。|用於綁定目標網格的骨架。|対象メッシュのバインド先アーマチュアです。
Choose how binding initializes the mesh's vertex groups and weights.|选择绑定时如何初始化网格的顶点组与权重。|選擇綁定時如何初始化網格的頂點群組與權重。|バインド時に頂点グループとウェイトを初期化する方法を選びます。
Mesh that provides the vertex groups and weights to transfer.|提供要传递的顶点组与权重的网格。|提供要轉移的頂點群組與權重的網格。|転送する頂点グループとウェイトを提供するメッシュです。
How target vertices are matched to the source mesh.|目标顶点和源网格之间的匹配方法。|目標頂點與來源網格之間的比對方法。|対象頂点をソースメッシュに対応づける方法です。
Remove unlocked weights below this value.|移除此值以下的未锁定权重。|移除此值以下的未鎖定權重。|この値を下回るロックされていないウェイトを削除します。
Maximum influences retained per vertex.|每个顶点最多保留的权重影响数。|每個頂點最多保留的權重影響數。|頂点ごとに保持する影響の最大数です。
Name of the scene to make current.|要切换到的场景名称。|要切換至的場景名稱。|切り替え先のシーン名です。
Create a scene with this name when no matching scene exists.|场景不存在时按此名称新建。|場景不存在時依此名稱建立。|一致するシーンがなければこの名前で新規作成します。
View layer to activate or configure. Leave empty for the current layer.|要激活或配置的视图层。留空时使用当前层。|要啟用或設定的視圖層。留空時使用目前圖層。|有効化または設定するビューレイヤーです。空欄では現在のレイヤーを使います。
Camera used for rendering the current scene.|用于渲染当前场景的相机。|用於算圖目前場景的攝影機。|現在のシーンのレンダーで使用するカメラです。
Name of the world datablock. Leave empty to unlink the current world.|世界环境数据块的名称。留空时解除当前世界环境关联。|世界環境資料區塊的名稱。留空時解除目前世界環境連結。|ワールドデータブロックの名前です。空欄では現在のワールドを解除します。
Collection affected by the selected operation.|所选操作作用的集合。|所選操作作用的集合。|選択した操作の対象コレクションです。
Exclude the collection from this view layer.|将集合从此视图层排除。|將集合從此視圖層排除。|このビューレイヤーからコレクションを除外します。
Use the collection as a holdout mask in this view layer.|在此视图层中将集合用作遮罩。|在此視圖層中將集合用作遮罩。|このビューレイヤーでコレクションをホールドアウトマスクとして使用します。
Render only the collection's indirect contribution.|仅渲染集合产生的间接贡献。|僅算圖集合產生的間接貢獻。|コレクションの間接的な寄与のみをレンダーします。
Include camera depth in the render passes.|输出相机深度通道。|輸出攝影機深度通道。|カメラからの深度パスを出力します。
Include mist depth in the render passes.|输出雾场深度通道。|輸出霧場深度通道。|ミスト深度パスを出力します。
Include surface normals in the render passes.|输出表面法线通道。|輸出表面法線通道。|表面法線パスを出力します。
Include ambient occlusion in the render passes.|输出环境光遮蔽通道。|輸出環境光遮蔽通道。|アンビエントオクルージョンパスを出力します。
Include a Cryptomatte pass for selecting objects in compositing.|输出用于在合成中选取物体的 Cryptomatte 通道。|輸出用於在合成中選取物件的 Cryptomatte 通道。|合成時にオブジェクトを選択する Cryptomatte パスを出力します。
Include a Cryptomatte pass for selecting materials in compositing.|输出用于在合成中选取材质的 Cryptomatte 通道。|輸出用於在合成中選取材質的 Cryptomatte 通道。|合成時にマテリアルを選択する Cryptomatte パスを出力します。
Include Cycles auxiliary passes for compositing denoising.|输出合成降噪用的 Cycles 辅助通道。|輸出供合成降噪使用的 Cycles 輔助通道。|合成時のノイズ除去用に Cycles の補助パスを出力します。
Choose an object list, a specific asset type, or any eligible local datablock.|选择物体列表、指定资产类型，或符合条件的任意本地数据块。|選擇物件清單、指定資產類型，或符合條件的任意本地資料區塊。|オブジェクトリスト、特定のアセットタイプ、または対象となる任意のローカルデータブロックを選びます。
Material datablock to use as the asset target.|要作为资产目标的材质数据块。|要作為資產目標的材質資料區塊。|アセット操作の対象となるマテリアルです。
Name of the action to use as the asset target.|要作为资产目标的动作名称。|要作為資產目標的動作名稱。|アセット操作の対象となるアクション名です。
Search for an eligible local datablock or enter its type and name, such as NODETREE:My Group.|搜索符合条件的本地数据块，或输入类型和名称，例如 NODETREE:My Group。|搜尋符合條件的本地資料區塊，或輸入類型與名稱，例如 NODETREE:My Group。|対象となるローカルデータブロックを検索するか、NODETREE:My Group のように種類と名前を入力します。
Path to an image file to load as the asset preview.|要加载为资产预览图的图像文件。|要載入為資產預覽圖的影像檔案。|アセットのプレビューとして読み込む画像ファイルのパスです。
Author name stored in the asset metadata.|保存在资产元数据中的作者名称。|儲存在資產中繼資料中的作者名稱。|アセットのメタデータに保存する作者名です。
Description shown in the Asset Browser.|资产浏览器中显示的描述。|資產瀏覽器中顯示的描述。|アセットブラウザーに表示する説明です。
Asset tags separated by commas.|用逗号分隔资产标签。|用逗號分隔資產標籤。|アセットタグをカンマで区切って入力します。
UUID of the asset catalog. Leave empty to keep the existing catalog.|资产目录的 UUID。留空时保留原目录。|資產目錄的 UUID。留空時保留原目錄。|アセットカタログの UUID です。空欄では既存のカタログを保持します。
Process a single image or all eligible images in the file.|处理单张图像或工程内所有符合条件的图像。|處理單張影像或專案內所有符合條件的影像。|単一画像、またはファイル内の対象画像すべてを処理します。
Image datablock to process in Single Image mode.|单张图像模式下要处理的图像数据块。|單張影像模式下要處理的影像資料區塊。|単一画像モードで処理する画像データブロックです。
New image width in pixels.|调整后的图像宽度，单位为像素。|調整後的影像寬度，單位為像素。|変更後の画像幅をピクセル単位で指定します。
New image height in pixels.|调整后的图像高度，单位为像素。|調整後的影像高度，單位為像素。|変更後の画像の高さをピクセル単位で指定します。
Folder for the converted image files.|保存转换后图像文件的目录。|儲存轉換後影像檔案的目錄。|変換した画像ファイルを保存するフォルダーです。
Format used to write the converted images.|写入转换后图像时使用的文件格式。|寫入轉換後影像時使用的檔案格式。|変換した画像の書き出し形式です。
Point the image datablock to the newly converted file.|将图像数据块重新关联到新转换的文件。|將影像資料區塊重新連結至新轉換的檔案。|画像データブロックの参照先を変換後のファイルに変更します。
Number of images processed in All Images mode.|全部图像模式中实际处理的图像数。|全部影像模式中實際處理的影像數。|全画像モードで処理した画像数です。
Enable the scene's compositor stack for rendering.|渲染时启用场景的合成效果堆栈。|算圖時啟用場景的合成效果堆疊。|レンダー時にシーンのコンポジットスタックを有効にします。
Scene effect to edit or remove. Leave empty to use the active effect when editing.|要编辑或移除的场景效果。编辑时留空会使用活动效果。|要編輯或移除的場景效果。編輯時留空會使用作用中的效果。|編集または削除するシーンエフェクトです。編集時に空欄ならアクティブなエフェクトを使います。
Compositor node group assigned to the effect in the stack.|分配给堆栈中该效果的合成节点组。|指派給堆疊中該效果的合成節點群組。|スタック内のエフェクトに割り当てるコンポジターノードグループです。
Include this effect when rendering the scene.|渲染场景时使用此效果。|算圖場景時使用此效果。|シーンのレンダー時にこのエフェクトを適用します。
Include this effect in the compositor preview.|合成预览时使用此效果。|合成預覽時使用此效果。|コンポジターのプレビューにこのエフェクトを適用します。
Path used to write the output file or sequence.|写入输出文件或序列的路径。|寫入輸出檔案或序列的路徑。|出力ファイルまたはシーケンスを書き出すパスです。
Save the rendered image to disk in single-frame mode.|单帧模式下将渲染图像写入磁盘。|單影格模式下將算圖影像寫入磁碟。|単一フレームモードでレンダー画像をディスクに保存します。
Render the scene's frame range when enabled.|开启后渲染场景的帧范围。|啟用後算圖場景的影格範圍。|オンにするとシーンのフレーム範囲をレンダーします。
Folder containing the input image sequence.|输入图像序列所在目录。|輸入影像序列所在的目錄。|入力画像シーケンスの入ったフォルダーです。
Wildcard filter for sequence files, such as *.png.|用于筛选序列文件的通配符，例如 *.png。|用於篩選序列檔案的萬用字元，例如 *.png。|*.png など、シーケンスファイルを絞り込むワイルドカードです。
Optional audio file to add to the video.|要加入视频的可选音频文件。|要加入影片的選用音訊檔案。|動画に追加する任意の音声ファイルです。
File container used for the exported video.|导出视频使用的文件封装格式。|匯出影片使用的檔案容器格式。|書き出す動画のファイルコンテナーを指定します。
Video encoder. Choose a supported container and codec combination.|视频编码器。请选择受支持的封装与编码组合。|影片編碼器。請選擇支援的容器與編碼組合。|動画のエンコーダーです。対応するコンテナーとの組み合わせを選びます。
Compression quality used by the selected video encoder.|所选视频编码器使用的压缩质量。|所選影片編碼器使用的壓縮品質。|選択した動画エンコーダーの圧縮品質です。
Number of images encoded into the output video.|编码到输出视频中的图像数。|編碼至輸出影片中的影像數。|出力動画にエンコードした画像数です。
Bake to files on disk|将烘焙结果写为磁盘文件。|將烘焙結果寫為磁碟檔案。|ベイク結果をディスクに書き出します。
Bake directly into the blend file|直接烘焙到工程，保存时写入 .blend。|直接烘焙至專案，儲存時寫入 .blend。|埋め込みキャッシュとしてベイクし、.blend ファイルの保存時に書き込みます。
Use the modifier or bake node's storage settings|沿用修改器或烘焙节点的现有存储设置。|沿用修改器或烘焙節點的既有儲存設定。|モディファイアーまたはベイクノードの既存の保存設定を使います。
Embed the baked disk cache in the blend file|将已有磁盘缓存嵌入工程。|將既有磁碟快取內嵌至專案。|既存のディスクキャッシュを blend ファイルに埋め込みます。
Write the embedded cache back to disk|将内嵌缓存写回磁盘。|將內嵌快取寫回磁碟。|埋め込みキャッシュをディスクに書き戻します。
Append a compositor node group as a new effect.|将合成节点组作为新效果添加到堆栈末尾。|將合成節點群組作為新效果新增至堆疊末尾。|コンポジターノードグループを新しいエフェクトとして末尾に追加します。
Update an existing effect's node group and enable flags.|更新已有合成效果的节点组和启用状态。|更新既有合成效果的節點群組與啟用狀態。|既存のエフェクトのノードグループと有効状態を更新します。
Remove an effect from the scene stack.|从场景堆栈中移除效果。|從場景堆疊中移除效果。|シーンのスタックからエフェクトを削除します。
Render the scene using the enabled effects in stack order.|按堆栈顺序使用已启用的效果渲染场景。|依堆疊順序使用已啟用的效果算圖。|スタック順に有効なエフェクトを使ってシーンをレンダーします。
Choose from all local datablocks eligible as assets.|从所有可标记为资产的本地数据块中选择。|從所有可標記為資產的本地資料區塊中選擇。|アセットにできるすべてのローカルデータブロックから選びます。
"""

ENTRIES = {}
for row in (_ROWS.strip() + "\n" + _HELP.strip()).splitlines():
    source, simplified, traditional, japanese = row.split("|")
    ENTRIES[source] = simplified, traditional, japanese

