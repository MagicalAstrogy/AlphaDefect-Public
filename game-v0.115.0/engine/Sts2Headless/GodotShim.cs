using System.Diagnostics;
using System.Reflection;
using System.Runtime.CompilerServices;
using Godot;
using HarmonyLib;

namespace Sts2Headless;

/// <summary>
/// 没有 Godot 引擎时，GodotSharp 的原生函数指针都是空的，调用即段错误且不留信息。
/// 这里做两件事：
/// 1. 护栏：给 NativeFuncs 的每个方法加前缀，改为抛出带名字的托管异常，便于定位缺哪个替身；
/// 2. 替身：游戏逻辑层用到的少量 Godot 静态接口（日志、命令行、时间等）直接返回无界面下的合理值。
/// 补丁只打在 GodotSharp 的公开接口上，不碰 sts2.dll，游戏更新后通常不用改。
/// </summary>
public static class GodotShim
{
    public static readonly Harmony H = new("sts2headless.godot");
    static readonly Stopwatch Clock = Stopwatch.StartNew();
    public static bool Verbose;

    public static void Install()
    {
        InstallNativeGuard();
        Replace(typeof(GD), nameof(GD.Print), nameof(PrintToConsole));
        Replace(typeof(GD), nameof(GD.PrintErr), nameof(PrintErrToConsole));
        Replace(typeof(GD), nameof(GD.PrintRich), nameof(Swallow));
        Replace(typeof(GD), nameof(GD.PushError), nameof(PrintErrToConsole));
        Replace(typeof(GD), nameof(GD.PushWarning), nameof(Swallow));
        Replace(typeof(GD), nameof(GD.Randomize), nameof(Swallow));
        Replace(typeof(GD), nameof(GD.Seed), nameof(Swallow));
        Replace(typeof(GD), nameof(GD.Randi), nameof(ZeroUint));
        Replace(typeof(GD), nameof(GD.Randf), nameof(ZeroFloat));
        Replace(typeof(GD), nameof(GD.Randfn), nameof(RandRangeDouble));
        H.Patch(AccessTools.Method(typeof(GD), nameof(GD.RandRange), new[] { typeof(int), typeof(int) }),
            prefix: new HarmonyMethod(typeof(GodotShim).GetMethod(nameof(RandRangeInt), BindingFlags.NonPublic | BindingFlags.Static)));
        H.Patch(AccessTools.Method(typeof(GD), nameof(GD.RandRange), new[] { typeof(double), typeof(double) }),
            prefix: new HarmonyMethod(typeof(GodotShim).GetMethod(nameof(RandRangeDouble), BindingFlags.NonPublic | BindingFlags.Static)));
        Replace(typeof(OS), nameof(OS.GetCmdlineArgs), nameof(EmptyStrings));
        Replace(typeof(OS), nameof(OS.GetCmdlineUserArgs), nameof(EmptyStrings));
        Replace(typeof(OS), nameof(OS.HasFeature), nameof(False));
        Replace(typeof(OS), nameof(OS.IsDebugBuild), nameof(False));
        Replace(typeof(OS), nameof(OS.GetName), nameof(OsName));
        Replace(typeof(OS), nameof(OS.GetEnvironment), nameof(GetEnv));
        Replace(typeof(OS), nameof(OS.GetExecutablePath), nameof(ExePath));
        foreach (string ud in new[] { nameof(OS.GetUserDataDir), nameof(OS.GetDataDir), nameof(OS.GetConfigDir), nameof(OS.GetCacheDir) })
            Replace(typeof(OS), ud, nameof(UserDirPath));
        Replace(typeof(Engine), nameof(Engine.IsEditorHint), nameof(False));
        Replace(typeof(Engine), nameof(Engine.HasSingleton), nameof(False));
        Replace(typeof(Engine), nameof(Engine.GetFramesDrawn), nameof(ZeroInt));
        Replace(typeof(Engine), nameof(Engine.GetProcessFrames), nameof(ZeroUlong));
        Replace(typeof(Engine), nameof(Engine.GetPhysicsFrames), nameof(ZeroUlong));
        Replace(typeof(GodotObject), nameof(GodotObject.IsInstanceValid), nameof(False));
        Replace(typeof(Time), nameof(Time.GetTicksMsec), nameof(TicksMsec));
        Replace(typeof(Time), nameof(Time.GetTicksUsec), nameof(TicksUsec));
        H.Patch(AccessTools.Method(typeof(Callable), nameof(Callable.CallDeferred)),
            prefix: new HarmonyMethod(typeof(GodotShim).GetMethod(nameof(CallDeferred), BindingFlags.NonPublic | BindingFlags.Static)));
        // StringName / NodePath：界面类的静态构造里大量创建（方法名、输入动作名），无头下只做空占位
        var skipCtor = new HarmonyMethod(typeof(GodotShim).GetMethod(nameof(SkipCtor), BindingFlags.NonPublic | BindingFlags.Static));
        H.Patch(AccessTools.Constructor(typeof(StringName), new[] { typeof(string) }), prefix: skipCtor);
        H.Patch(AccessTools.Constructor(typeof(NodePath), new[] { typeof(string) }), prefix: skipCtor);
        // 帧耗时：逻辑层有约 20 处用 ((SceneTree)Engine.GetMainLoop()).Root.GetProcessDeltaTime() 决定是否插入动画等待，
        // 给一个假的主循环和根窗口，帧耗时返回很大的值，等待条件永远不成立
        Replace(typeof(Engine), nameof(Engine.GetMainLoop), nameof(FakeMainLoop));
        H.Patch(AccessTools.PropertyGetter(typeof(SceneTree), nameof(SceneTree.Root)),
            prefix: new HarmonyMethod(typeof(GodotShim).GetMethod(nameof(FakeRoot), BindingFlags.NonPublic | BindingFlags.Static)));
        H.Patch(AccessTools.Method(typeof(Node), nameof(Node.GetProcessDeltaTime)),
            prefix: new HarmonyMethod(typeof(GodotShim).GetMethod(nameof(HugeDelta), BindingFlags.NonPublic | BindingFlags.Static)));
        // 假界面对象上偶尔会调用的 Godot 节点与基类方法
        if (AccessTools.Constructor(typeof(GodotObject), new[] { typeof(bool) }) is { } goCtorBool)
            H.Patch(goCtorBool, prefix: skipCtor);
        if (AccessTools.Method(typeof(GodotObject), "ClassDB_get_method_with_compatibility") is { } classDbMethod)
            H.Patch(classDbMethod, prefix: new HarmonyMethod(typeof(GodotShim).GetMethod(nameof(ZeroIntPtr), BindingFlags.NonPublic | BindingFlags.Static)));
        if (AccessTools.Method(typeof(GodotObject), "Dispose", new[] { typeof(bool) }) is { } disposeBool)
            H.Patch(disposeBool, prefix: skipCtor);
        if (AccessTools.Method(typeof(GodotObject), nameof(GodotObject.HasMethod), new[] { typeof(StringName) }) is { } hasMethod)
            H.Patch(hasMethod, prefix: new HarmonyMethod(typeof(GodotShim).GetMethod(nameof(False), BindingFlags.NonPublic | BindingFlags.Static)));
        if (typeof(Node).GetMethods(BindingFlags.Instance | BindingFlags.Public)
                .FirstOrDefault(m => m.Name == nameof(Node.GetNodeOrNull) && !m.IsGenericMethod && m.GetParameters().Length == 1) is { } getNodeOrNull)
            H.Patch(getNodeOrNull, prefix: new HarmonyMethod(typeof(GodotShim).GetMethod(nameof(ReturnNull), BindingFlags.NonPublic | BindingFlags.Static)));
        if (AccessTools.Method(typeof(Node), nameof(Node.HasNode), new[] { typeof(NodePath) }) is { } hasNode)
            H.Patch(hasNode, prefix: new HarmonyMethod(typeof(GodotShim).GetMethod(nameof(False), BindingFlags.NonPublic | BindingFlags.Static)));
        if (AccessTools.Method(typeof(Node), nameof(Node.GetChildCount), new[] { typeof(bool) }) is { } getChildCount)
            H.Patch(getChildCount, prefix: new HarmonyMethod(typeof(GodotShim).GetMethod(nameof(ZeroInt), BindingFlags.NonPublic | BindingFlags.Static)));
        if (AccessTools.Method(typeof(Node), nameof(Node.IsInsideTree)) is { } isInsideTree)
            H.Patch(isInsideTree, prefix: new HarmonyMethod(typeof(GodotShim).GetMethod(nameof(False), BindingFlags.NonPublic | BindingFlags.Static)));
        if (AccessTools.Method(typeof(Node), nameof(Node.SetProcess), new[] { typeof(bool) }) is { } setProcess)
            H.Patch(setProcess, prefix: skipCtor);
        H.Patch(AccessTools.Method(typeof(CanvasItem), nameof(CanvasItem.SetVisible)), prefix: skipCtor);
        if (AccessTools.Method(typeof(CanvasItem), nameof(CanvasItem.QueueRedraw)) is { } queueRedraw)
            H.Patch(queueRedraw, prefix: skipCtor);
        foreach (MethodInfo m in typeof(GodotObject).GetMethods(BindingFlags.Instance | BindingFlags.Public).Where(m => m.Name == nameof(GodotObject.Connect)))
            H.Patch(m, prefix: new HarmonyMethod(typeof(GodotShim).GetMethod(nameof(OkError), BindingFlags.NonPublic | BindingFlags.Static)));
        // 资源：无头下不加载任何贴图、场景、音频；仅对磁盘上存在的 .json 本地化表返回 true（供 ModManager.GetModdedLocTables 合并模组文本）
        Replace(typeof(ResourceLoader), nameof(ResourceLoader.Exists), nameof(ResourceExistsJson));
        foreach (MethodInfo m in typeof(ResourceLoader).GetMethods(BindingFlags.Static | BindingFlags.Public).Where(m => m.Name == nameof(ResourceLoader.Load)))
            H.Patch(m.IsGenericMethodDefinition ? m.MakeGenericMethod(typeof(Resource)) : m,
                prefix: new HarmonyMethod(typeof(GodotShim).GetMethod(nameof(ReturnNull), BindingFlags.NonPublic | BindingFlags.Static)));
        Replace(typeof(ProjectSettings), nameof(ProjectSettings.GlobalizePath), nameof(GlobalizePath));
        Replace(typeof(ProjectSettings), nameof(ProjectSettings.LoadResourcePack), nameof(True));
        Replace(typeof(ProjectSettings), nameof(ProjectSettings.HasSetting), nameof(False));
        Replace(typeof(ProjectSettings), nameof(ProjectSettings.SetSetting), nameof(Swallow));
        Replace(typeof(ResourceUid), nameof(ResourceUid.EnsurePath), nameof(PassThroughString));
        Replace(typeof(ResourceUid), nameof(ResourceUid.IdToText), nameof(EmptyString));
        Replace(typeof(ResourceUid), nameof(ResourceUid.TextToId), nameof(ZeroLong));
        Replace(typeof(ResourceUid), nameof(ResourceUid.HasId), nameof(False));
        Replace(typeof(DirAccess), nameof(DirAccess.DirExistsAbsolute), nameof(DirExists));
        Replace(typeof(DirAccess), nameof(DirAccess.MakeDirAbsolute), nameof(MakeDir));
        Replace(typeof(DirAccess), nameof(DirAccess.MakeDirRecursiveAbsolute), nameof(MakeDir));
        Replace(typeof(DirAccess), nameof(DirAccess.GetFilesAt), nameof(GetFilesAt));
        Replace(typeof(DirAccess), nameof(DirAccess.GetDirectoriesAt), nameof(GetDirectoriesAt));
        Replace(typeof(DirAccess), nameof(DirAccess.CopyAbsolute), nameof(CopyAbsolute));
        Replace(typeof(DirAccess), nameof(DirAccess.RemoveAbsolute), nameof(OkError));
        Replace(typeof(DirAccess), nameof(DirAccess.RenameAbsolute), nameof(OkError));
        H.Patch(AccessTools.Method(typeof(DirAccess), nameof(DirAccess.Open), new[] { typeof(string) }),
            prefix: new HarmonyMethod(typeof(GodotShim).GetMethod(nameof(DirOpen), BindingFlags.NonPublic | BindingFlags.Static)));
        foreach (MethodInfo m in typeof(DirAccess).GetMethods(BindingFlags.Instance | BindingFlags.Public)
                     .Where(m => m.Name is nameof(DirAccess.Rename) or nameof(DirAccess.Remove) or nameof(DirAccess.MakeDir) or nameof(DirAccess.MakeDirRecursive) or nameof(DirAccess.ListDirBegin)))
            H.Patch(m, prefix: new HarmonyMethod(typeof(GodotShim).GetMethod(nameof(OkError), BindingFlags.NonPublic | BindingFlags.Static)));
        if (AccessTools.Method(typeof(DirAccess), nameof(DirAccess.GetNext)) is { } daNext)
            H.Patch(daNext, prefix: new HarmonyMethod(typeof(GodotShim).GetMethod(nameof(EmptyString), BindingFlags.NonPublic | BindingFlags.Static)));
        if (AccessTools.Method(typeof(DirAccess), nameof(DirAccess.ListDirEnd)) is { } daEnd)
            H.Patch(daEnd, prefix: skipCtor);
        H.Patch(AccessTools.Method(typeof(DirAccess), nameof(DirAccess.FileExists), new[] { typeof(string) }),
            prefix: new HarmonyMethod(typeof(GodotShim).GetMethod(nameof(DirFileExists), BindingFlags.NonPublic | BindingFlags.Static)));
        Replace(typeof(Godot.FileAccess), nameof(Godot.FileAccess.FileExists), nameof(FileExists));
        Replace(typeof(Godot.FileAccess), nameof(Godot.FileAccess.GetFileAsString), nameof(GetFileAsString));
        H.Patch(AccessTools.Method(typeof(Godot.FileAccess), nameof(Godot.FileAccess.Open), new[] { typeof(string), typeof(Godot.FileAccess.ModeFlags) }),
            prefix: new HarmonyMethod(typeof(GodotShim).GetMethod(nameof(FileOpen), BindingFlags.NonPublic | BindingFlags.Static)));
        foreach (MethodInfo m in typeof(Godot.FileAccess).GetMethods(BindingFlags.Instance | BindingFlags.Public).Where(m => m.Name == nameof(Godot.FileAccess.GetAsText)))
            H.Patch(m, prefix: new HarmonyMethod(typeof(GodotShim).GetMethod(nameof(FileGetAsText), BindingFlags.NonPublic | BindingFlags.Static)));
        if (AccessTools.Method(typeof(Godot.FileAccess), nameof(Godot.FileAccess.GetLength)) is { } faLen)
            H.Patch(faLen, prefix: new HarmonyMethod(typeof(GodotShim).GetMethod(nameof(FileGetLength), BindingFlags.NonPublic | BindingFlags.Static)));
        if (AccessTools.Method(typeof(Godot.FileAccess), nameof(Godot.FileAccess.GetBuffer), new[] { typeof(long) }) is { } faBuf)
            H.Patch(faBuf, prefix: new HarmonyMethod(typeof(GodotShim).GetMethod(nameof(FileGetBuffer), BindingFlags.NonPublic | BindingFlags.Static)));
        foreach (MethodInfo m in typeof(Godot.FileAccess).GetMethods(BindingFlags.Instance | BindingFlags.Public)
                     .Where(m => m.Name is nameof(Godot.FileAccess.StoreString) or nameof(Godot.FileAccess.StoreBuffer)))
            H.Patch(m, prefix: new HarmonyMethod(typeof(GodotShim).GetMethod(nameof(True), BindingFlags.NonPublic | BindingFlags.Static)));
        foreach (MethodInfo m in typeof(Godot.FileAccess).GetMethods(BindingFlags.Instance | BindingFlags.Public)
                     .Where(m => m.Name is nameof(Godot.FileAccess.Close) or nameof(Godot.FileAccess.Flush)))
            H.Patch(m, prefix: skipCtor);
        if (AccessTools.Method(typeof(Godot.FileAccess), nameof(Godot.FileAccess.GetError)) is { } faErr)
            H.Patch(faErr, prefix: new HarmonyMethod(typeof(GodotShim).GetMethod(nameof(OkError), BindingFlags.NonPublic | BindingFlags.Static)));
        Replace(typeof(DisplayServer), nameof(DisplayServer.GetName), nameof(HeadlessDisplayName));
        Replace(typeof(Godot.Bridge.ScriptManagerBridge), nameof(Godot.Bridge.ScriptManagerBridge.LookupScriptsInAssembly), nameof(Swallow));
        Replace(typeof(TranslationServer), nameof(TranslationServer.SetLocale), nameof(Swallow));
        Replace(typeof(TranslationServer), nameof(TranslationServer.GetLocale), nameof(DefaultLocale));
        Replace(typeof(AudioServer), nameof(AudioServer.GetBusIndex), nameof(ZeroInt));
        H.Patch(AccessTools.PropertyGetter(typeof(AudioServer), nameof(AudioServer.BusCount)),
            prefix: new HarmonyMethod(typeof(GodotShim).GetMethod(nameof(OneInt), BindingFlags.NonPublic | BindingFlags.Static)));
        foreach (string ab in new[] { nameof(AudioServer.AddBus), nameof(AudioServer.SetBusName), nameof(AudioServer.SetBusSend), nameof(AudioServer.SetBusVolumeDb), nameof(AudioServer.SetBusMute) })
            Replace(typeof(AudioServer), ab, nameof(Swallow));
        Replace(typeof(RenderingServer), nameof(RenderingServer.GetRenderingDevice), nameof(ReturnNull));
        Replace(typeof(RenderingServer), nameof(RenderingServer.CreateLocalRenderingDevice), nameof(ReturnNull));
        Replace(typeof(RenderingServer), nameof(RenderingServer.GetCurrentRenderingMethod), nameof(EmptyString));
        Replace(typeof(RenderingServer), nameof(RenderingServer.GetCurrentRenderingDriverName), nameof(EmptyString));
        Replace(typeof(RenderingServer), nameof(RenderingServer.GetVideoAdapterName), nameof(EmptyString));
        Replace(typeof(RenderingServer), nameof(RenderingServer.CallOnRenderThread), nameof(Swallow));
        Replace(typeof(RenderingServer), nameof(RenderingServer.ForceDraw), nameof(Swallow));
        foreach (MethodInfo m in typeof(RenderingServer).GetMethods(BindingFlags.Static | BindingFlags.Public)
                     .Where(m => m.Name.StartsWith("add_Frame", StringComparison.Ordinal) || m.Name.StartsWith("remove_Frame", StringComparison.Ordinal)))
            H.Patch(m, prefix: skipCtor);
        if (AccessTools.PropertyGetter(typeof(RenderingServer), nameof(RenderingServer.Singleton)) is { } rsSing)
            H.Patch(rsSing, prefix: new HarmonyMethod(typeof(GodotShim).GetMethod(nameof(ReturnNull), BindingFlags.NonPublic | BindingFlags.Static)));
        Replace(typeof(Performance), nameof(Performance.GetMonitor), nameof(ZeroDouble));
        Replace(typeof(Color), nameof(Color.FromString), nameof(ColorFromString));
    }

    /// <summary>
    /// 用一张“陷阱表”初始化 NativeFuncs：每个原生函数指针都指向 Trap。
    /// 这些方法大多是 AggressiveInlining，Harmony 拦不住，只能在指针这一层兜底。
    /// </summary>
    static unsafe void InstallNativeGuard()
    {
        Type nf = typeof(GodotObject).Assembly.GetType("Godot.NativeInterop.NativeFuncs")!;
        Type cb = nf.GetNestedType("UnmanagedCallbacks", BindingFlags.NonPublic)!;
        int size = (int)typeof(System.Runtime.CompilerServices.Unsafe).GetMethod("SizeOf")!.MakeGenericMethod(cb).Invoke(null, null)!;
        nint table = System.Runtime.InteropServices.Marshal.AllocHGlobal(size);
        delegate* unmanaged<void> trap = &Trap;
        for (int i = 0; i < size / sizeof(nint); i++) ((nint*)table)[i] = (nint)trap;
        // 类的静态构造里拿原生构造器与方法句柄：构造器返回非零假函数指针（返回 0 会抛 NativeConstructorNotFoundException），实例构造已由 Harmony 跳过
        delegate* unmanaged<nint, nint> dummyCtor = &NativeGetDummyCtor;
        delegate* unmanaged<nint, nint, nint> zero2 = &NativeZero2;
        delegate* unmanaged<nint, nint, ulong, nint> zero3 = &NativeZero3;
        delegate* unmanaged<nint, void> noop1 = &NativeNoOp1;
        SetCallback(cb, table, "godotsharp_get_class_constructor", (nint)dummyCtor);
        SetCallback(cb, table, "godotsharp_method_bind_get_method", (nint)zero2);
        SetCallback(cb, table, "godotsharp_method_bind_get_method_with_compatibility", (nint)zero3);
        foreach (string dn in new[] { "godotsharp_string_name_destroy", "godotsharp_node_path_destroy", "godotsharp_callable_destroy", "godotsharp_variant_destroy", "godotsharp_string_destroy" })
            SetCallback(cb, table, dn, (nint)noop1);
        nf.GetMethod("Initialize")!.Invoke(null, new object[] { table, size });
        if (Verbose) Console.Error.WriteLine($"[shim] 原生陷阱表：{size / sizeof(nint)} 项");
    }

    static unsafe void SetCallback(Type cb, nint table, string fieldName, nint fnPtr)
    {
        if (cb.GetField(fieldName, BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance) != null)
        {
            int off = (int)System.Runtime.InteropServices.Marshal.OffsetOf(cb, fieldName);
            *(nint*)(table + off) = fnPtr;
        }
    }

    [System.Runtime.InteropServices.UnmanagedCallersOnly] static nint NativeDummyInstance(byte _) => 1;
    [System.Runtime.InteropServices.UnmanagedCallersOnly] static unsafe nint NativeGetDummyCtor(nint _) => (nint)(delegate* unmanaged<byte, nint>)&NativeDummyInstance;
    [System.Runtime.InteropServices.UnmanagedCallersOnly] static nint NativeZero2(nint a, nint b) => 0;
    [System.Runtime.InteropServices.UnmanagedCallersOnly] static nint NativeZero3(nint a, nint b, ulong c) => 0;
    [System.Runtime.InteropServices.UnmanagedCallersOnly] static void NativeNoOp1(nint a) { }

    [System.Runtime.InteropServices.UnmanagedCallersOnly]
    static void Trap()
    {
        Console.Error.WriteLine("无头模式下调用了 Godot 原生接口，调用栈：");
        Console.Error.WriteLine(new StackTrace(1, true).ToString());
        Console.Error.Flush();
        System.Environment.Exit(97);
    }

    /// <summary>把 type 上所有名为 name 的方法（含重载）替换为 GodotShim 上的 replacement 前缀。</summary>
    static void Replace(Type type, string name, string replacement)
    {
        var prefix = new HarmonyMethod(typeof(GodotShim).GetMethod(replacement, BindingFlags.NonPublic | BindingFlags.Static));
        foreach (MethodInfo m in type.GetMethods(BindingFlags.Static | BindingFlags.Public).Where(m => m.Name == name))
            H.Patch(m, prefix: prefix);
    }

    static bool Swallow() => false;
    static bool PrintToConsole(object[] __args)
    {
        if (Verbose) Console.Error.WriteLine("[gd] " + string.Join(" ", FlattenArgs(__args)));
        return false;
    }
    /// <summary>游戏日志里的错误，按“异常类型 + 第一个出错位置”归类计数。无头运行中的每一条错误都可能意味着逻辑被中断。</summary>
    public static readonly Dictionary<string, int> Errors = new();
    /// <summary>累计错误条数与最近一条（RunSession 据此把出错的对局按卡住结束：TaskHelper.RunSafely 等只记日志、不抛出）。</summary>
    public static int ErrorTotal;
    internal static int ConsecutiveSameError { get; private set; }
    public static string LastError = "";
    /// <summary>最近一条错误的全文（含调用栈），卡住时写进引擎日志留现场（LastError 只是归类用的前 120 字）。</summary>
    public static string LastErrorFull = "";
    /// <summary>游戏自己只记日志、流程照常往下走的错误：仍按类计数留档（Errors、BenignTotal），但不计入 ErrorTotal，不判卡住。
    /// “Tried to pop model … from stack of player choice context”：出牌包装（CardModel.OnPlayWrapper）在玩家死亡等情况下提前返回，
    /// 没把牌出栈，外层钩子出栈时对不上；PlayerChoiceContext.PopModel 只记一条错误。低语耳环（瓦库代打第一回合）、
    /// 乱战（回合开始自动打出牌堆顶）代打时玩家被打死就会出现，原来整局被判卡住（2026-10-27 查明，训练里约占卡住的九成），
    /// 真游戏里接着进入死亡结算。</summary>
    static readonly string[] BenignPrefixes = { "[ERROR] Tried to pop model " };
    public static int BenignTotal;

    static bool PrintErrToConsole(object[] __args)
    {
        string text = string.Join(" ", FlattenArgs(__args));
        if (Verbose) Console.Error.WriteLine("[godot] " + text);
        var lines = text.Split('\n');
        string key = lines[0].Length > 120 ? lines[0][..120] : lines[0];
        string? at = lines.Skip(1).Select(l => l.Trim()).FirstOrDefault(l => l.StartsWith("at "));
        if (at != null) key += " " + at;
        Errors[key] = Errors.GetValueOrDefault(key) + 1;
        if (BenignPrefixes.Any(p => text.TrimStart().StartsWith(p))) { BenignTotal++; return false; }
        ConsecutiveSameError = key == LastError ? ConsecutiveSameError + 1 : 1;
        ErrorTotal++; LastError = key; LastErrorFull = text;
        return false;
    }
    static IEnumerable<object?> FlattenArgs(object[] args) =>
        args.SelectMany(a => a is object[] arr ? arr : new[] { a });
    static bool EmptyStrings(ref string[] __result) { __result = Array.Empty<string>(); return false; }
    static bool False(ref bool __result) { __result = false; return false; }
    static bool OsName(ref string __result) { __result = "Windows"; return false; }
    static bool GetEnv(string __0, ref string __result) { __result = System.Environment.GetEnvironmentVariable(__0) ?? ""; return false; }
    static bool ExePath(ref string __result) { __result = Path.Combine(GameAssemblies.Dir, "SlayTheSpire2.exe"); return false; }
    static bool UserDirPath(ref string __result) { __result = VirtualFs.UserDir; return false; }
    static bool ZeroUlong(ref ulong __result) { __result = 0uL; return false; }
    /// <summary>“下一帧调用”改为排到消息泵队尾；已被置空的 Callable（如模组预热音频的 Callable.From）直接跳过。</summary>
    static bool CallDeferred(ref Callable __instance, Variant[] __0)
    {
        Delegate? d = __instance.Delegate;
        if (d == null) return false;
        if (__0.Length != 0) throw new NotSupportedException("CallDeferred 带参数");
        Pump.Instance.Post(_ => d.DynamicInvoke(), null);
        return false;
    }

    static bool SkipCtor() => false;
    static readonly SceneTree MainLoop = FakeUi.Create<SceneTree>();
    static readonly Window RootWindow = FakeUi.Create<Window>();
    static bool FakeMainLoop(ref MainLoop __result) { __result = MainLoop; return false; }
    static bool FakeRoot(ref Window __result) { __result = RootWindow; return false; }
    static bool HugeDelta(ref double __result) { __result = 1e9; return false; }
    static bool ReturnNull(ref object? __result) { __result = null; return false; }
    static bool True(ref bool __result) { __result = true; return false; }
    static bool ZeroInt(ref int __result) { __result = 0; return false; }
    static bool ZeroUint(ref uint __result) { __result = 0u; return false; }
    static bool ZeroFloat(ref float __result) { __result = 0f; return false; }
    static bool PassThroughFloat(float __0, ref float __result) { __result = __0; return false; }
    static bool RandRangeInt(int __0, ref int __result) { __result = __0; return false; }
    static bool RandRangeDouble(double __0, ref double __result) { __result = __0; return false; }
    static bool OneInt(ref int __result) { __result = 1; return false; }
    static bool ZeroLong(ref long __result) { __result = 0L; return false; }
    static bool ZeroIntPtr(ref IntPtr __result) { __result = IntPtr.Zero; return false; }
    static bool ZeroDouble(ref double __result) { __result = 0.0; return false; }
    static bool EmptyString(ref string __result) { __result = ""; return false; }
    static bool PassThroughString(string __0, ref string __result) { __result = __0 ?? ""; return false; }
    static bool HeadlessDisplayName(ref string __result) { __result = "headless"; return false; }
    static bool DefaultLocale(ref string __result) { __result = "en"; return false; }
    static bool OkError(ref Error __result) { __result = Error.Ok; return false; }
    static bool ResourceExistsJson(string __0, ref bool __result)
    {
        __result = __0 != null && __0.EndsWith(".json", StringComparison.OrdinalIgnoreCase) && File.Exists(VirtualFs.Map(__0));
        return false;
    }
    static bool GlobalizePath(string __0, ref string __result) { __result = VirtualFs.Map(__0); return false; }
    static bool DirExists(string __0, ref bool __result) { __result = Directory.Exists(VirtualFs.Map(__0)); return false; }
    static readonly ConditionalWeakTable<DirAccess, string> OpenDirectories = new();
    static bool DirFileExists(DirAccess __instance, string __0, ref bool __result)
    {
        string path = VirtualFs.Map(__0);
        if (!Path.IsPathRooted(path) && OpenDirectories.TryGetValue(__instance, out string? root))
            path = Path.Combine(root, path);
        __result = Path.IsPathRooted(path) && File.Exists(path);
        return false;
    }

    static bool DirOpen(string __0, ref DirAccess? __result)
    {
        var da = FakeUi.Create<DirAccess>();
        GodotNativePtrField?.SetValue(da, (IntPtr)1);
        OpenDirectories.Add(da, VirtualFs.Map(__0));
        __result = da;
        return false;
    }
    static bool MakeDir(string __0, ref Error __result) { Directory.CreateDirectory(VirtualFs.Map(__0)); __result = Error.Ok; return false; }
    static bool GetFilesAt(string __0, ref string[] __result)
    {
        string mapped = VirtualFs.Map(__0);
        __result = Directory.Exists(mapped) ? Directory.GetFiles(mapped).Select(Path.GetFileName).ToArray()! : Array.Empty<string>();
        return false;
    }
    static bool GetDirectoriesAt(string __0, ref string[] __result)
    {
        string mapped = VirtualFs.Map(__0);
        __result = Directory.Exists(mapped) ? Directory.GetDirectories(mapped).Select(Path.GetFileName).ToArray()! : Array.Empty<string>();
        return false;
    }
    static bool CopyAbsolute(string __0, string __1, ref Error __result)
    {
        string src = VirtualFs.Map(__0), dst = VirtualFs.Map(__1);
        if (!File.Exists(src)) { __result = Error.FileNotFound; return false; }
        Directory.CreateDirectory(Path.GetDirectoryName(dst)!);
        File.Copy(src, dst, overwrite: true);
        __result = Error.Ok;
        return false;
    }
    static readonly FieldInfo? GodotNativePtrField = AccessTools.Field(typeof(GodotObject), "nativePtr") ?? AccessTools.Field(typeof(GodotObject), "NativePtr");
    static readonly ConditionalWeakTable<Godot.FileAccess, string> OpenFiles = new();
    static bool FileExists(string __0, ref bool __result) { __result = File.Exists(VirtualFs.Map(__0)); return false; }
    static bool GetFileAsString(string __0, ref string __result)
    {
        string mapped = VirtualFs.Map(__0);
        __result = File.Exists(mapped) ? File.ReadAllText(mapped) : "";
        return false;
    }
    static bool FileOpen(string __0, Godot.FileAccess.ModeFlags __1, ref Godot.FileAccess? __result)
    {
        string mapped = VirtualFs.Map(__0);
        if (__1 == Godot.FileAccess.ModeFlags.Read && !File.Exists(mapped)) { __result = null; return false; }
        if (__1 != Godot.FileAccess.ModeFlags.Read)
        {
            Directory.CreateDirectory(Path.GetDirectoryName(mapped)!);
            if (!File.Exists(mapped)) File.WriteAllBytes(mapped, Array.Empty<byte>());
        }
        var fa = FakeUi.Create<Godot.FileAccess>();
        GodotNativePtrField?.SetValue(fa, (IntPtr)1);
        OpenFiles.AddOrUpdate(fa, mapped);
        __result = fa;
        return false;
    }
    static bool FileGetAsText(Godot.FileAccess __instance, ref string __result)
    {
        __result = OpenFiles.TryGetValue(__instance, out string? p) && File.Exists(p) ? File.ReadAllText(p) : "";
        return false;
    }
    static bool FileGetLength(Godot.FileAccess __instance, ref ulong __result)
    {
        __result = OpenFiles.TryGetValue(__instance, out string? p) && File.Exists(p) ? (ulong)new FileInfo(p).Length : 0uL;
        return false;
    }
    static bool FileGetBuffer(Godot.FileAccess __instance, long __0, ref byte[] __result)
    {
        if (!OpenFiles.TryGetValue(__instance, out string? p) || !File.Exists(p) || __0 <= 0) { __result = Array.Empty<byte>(); return false; }
        byte[] all = File.ReadAllBytes(p);
        __result = __0 >= all.Length ? all : all[..(int)__0];
        return false;
    }
    static bool ColorFromString(string __0, Color __1, ref Color __result)
    {
        __result = __1;
        if (string.IsNullOrWhiteSpace(__0)) return false;
        string s = __0.Trim().TrimStart('#');
        if (s.Length is 6 or 8 && uint.TryParse(s, System.Globalization.NumberStyles.HexNumber, null, out uint hex))
        {
            if (s.Length == 6) hex = (hex << 8) | 0xFFu;
            __result = new Color(
                ((hex >> 24) & 0xFF) / 255f,
                ((hex >> 16) & 0xFF) / 255f,
                ((hex >> 8) & 0xFF) / 255f,
                (hex & 0xFF) / 255f);
        }
        return false;
    }
    static bool TicksMsec(ref ulong __result) { __result = (ulong)Clock.ElapsedMilliseconds; return false; }
    static bool TicksUsec(ref ulong __result) { __result = (ulong)(Clock.ElapsedTicks * 1_000_000 / Stopwatch.Frequency); return false; }
}
