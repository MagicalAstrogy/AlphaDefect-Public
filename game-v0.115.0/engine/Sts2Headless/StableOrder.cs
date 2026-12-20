using System.Collections.Concurrent;
using System.Reflection;
using System.Runtime.CompilerServices;
using HarmonyLib;
using MegaCrit.Sts2.Core.Models;
using STS2RitsuLib.Models.Capabilities;

namespace Sts2Headless;

internal static class StableOrder
{
    static readonly Type Listener = typeof(IModelCapabilityHookListener);
    static readonly ConcurrentDictionary<Type, bool> StableTypes = new();
    static AccessTools.FieldRef<ModelCapabilitySet, IModelCapability[]?> Snapshot = null!;
    internal static void Install(Harmony h, Assembly runtime)
    {
        var field = AccessTools.DeclaredField(typeof(ModelCapabilitySet), "_ownerHookCandidateSnapshot");
        if (field?.FieldType != typeof(IModelCapability[])) return;
        Snapshot = AccessTools.FieldRefAccess<ModelCapabilitySet,IModelCapability[]?>(field);
        var host = runtime.GetType("STS2RitsuLib.Models.Capabilities.ModelCapabilityHookListeners");
        var method = host?.GetMethod("GetOwnerHookCapabilities", BindingFlags.NonPublic | BindingFlags.Static,
            null, new[] { typeof(AbstractModel) }, null);
        if (method == null || !method.ReturnType.IsValueType || method.ReturnType.IsByRefLike ||
            Harmony.GetPatchInfo(method) is { Owners.Count: > 0 }) return;
        var patch = typeof(Cache<>).MakeGenericType(method.ReturnType);
        h.Patch(method, prefix:new HarmonyMethod(patch, "Prefix"), postfix:new HarmonyMethod(patch, "Postfix"));
    }

    static bool Literal(MethodInfo method)
    {
        if (Harmony.GetPatchInfo(method) is { Owners.Count: > 0 }) return false;
        var il = method.GetMethodBody()?.GetILAsByteArray();
        return il is [>= 0x15 and <= 0x1e, 0x2a] or [0x1f, _, 0x2a] or [0x20, _, _, _, _, 0x2a];
    }
    static bool Stable(IModelCapability cap) => StableTypes.GetOrAdd(cap.GetType(), static t =>
        Listener.IsAssignableFrom(t) && t.GetInterfaceMap(Listener).TargetMethods.All(Literal));

    static class Cache<T> where T : struct
    {
        sealed record SnapshotResult(bool Valid,T Value);
        static readonly ConditionalWeakTable<IModelCapability[],SnapshotResult> Memos = new();

        public static bool Prefix(AbstractModel __0, ref T __result, out IModelCapability[]? __state)
        {
            __state = null;
            if (!ModelCapabilities.TryGet(__0, out var set) || Snapshot(set) is not { Length: >= 2 } entries)
                return true;
            if (!Memos.TryGetValue(entries, out var cached))
            {
                __state = entries;
                return true;
            }
            if (!cached.Valid) return true;
            __result = cached.Value;
            return false;
        }

        public static void Postfix(AbstractModel __0, T __result, IModelCapability[]? __state)
        {
            if (__state == null || !ModelCapabilities.TryGet(__0, out var set) ||
                !ReferenceEquals(__state, Snapshot(set))) return;
            bool stable = Array.TrueForAll(__state, Stable);
            Memos.TryAdd(__state, new SnapshotResult(stable, stable ? __result : default));
        }
    }
}
