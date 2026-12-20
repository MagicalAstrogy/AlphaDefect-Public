using System.Reflection;
using System.Runtime.CompilerServices;
using HarmonyLib;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Runs;

namespace Sts2Headless;

/// <summary>
/// RitsuLib 0.6.18 的可选缓冲池在每轮枚举时给迭代器注册弱引用，再在 Dispose 时删除。
/// 单局单进程的无头模拟里，原生局部列表更快，也无需跨快照维护池状态。
/// 只撤销两对缓冲区分配与归还补丁。保留原始枚举、有效性检查、模组扩展及顺序。
/// </summary>
internal static class NativeHookBuffers
{
    internal static void Install(Harmony harmony, Assembly runtime)
    {
        if (Environment.GetEnvironmentVariable("STS2_NO_PERF") != null ||
            Environment.GetEnvironmentVariable("STS2_NO_PERF_HOOKS") != null ||
            runtime.GetName().Version != new Version(0, 6, 18, 0))
            return;

        const string host = "STS2RitsuLib.Lifecycle.Patches.HookListenerSnapshotPatches";
        const BindingFlags methods = BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Static | BindingFlags.DeclaredOnly;
        var rent = runtime.GetType(host + "+SnapshotPatch")?.GetMethod("Transpiler", methods);
        var release = runtime.GetType(host + "+DisposePatch")?.GetMethod("Postfix", methods);
        if (rent == null || release == null) return;

        var matched = new List<(MethodInfo Move, MethodInfo Dispose)>();
        foreach (var iterator in new[] {
            AccessTools.DeclaredMethod(typeof(CombatState), "IterateHookListeners", Type.EmptyTypes),
            AccessTools.DeclaredMethod(typeof(RunState), "IterateHookListeners", new[] { typeof(ICombatState) }) })
        {
            var state = iterator?.GetCustomAttribute<IteratorStateMachineAttribute>()?.StateMachineType;
            if (state == null || !typeof(IDisposable).IsAssignableFrom(state)) return;
            var move = AccessTools.DeclaredMethod(state, "MoveNext");
            var dispose = state.GetInterfaceMap(typeof(IDisposable)).TargetMethods.Single();
            if (move == null ||
                Harmony.GetPatchInfo(move)?.Transpilers.Count(p => p.PatchMethod == rent) != 1 ||
                Harmony.GetPatchInfo(dispose)?.Postfixes.Count(p => p.PatchMethod == release) != 1)
                return;
            matched.Add((move, dispose));
        }

        foreach (var (move, dispose) in matched)
        {
            harmony.Unpatch(move, rent);
            harmony.Unpatch(dispose, release);
        }
        Console.Error.WriteLine("[runner] Native hook buffers restored for " + matched.Count + " iterators");
    }
}
