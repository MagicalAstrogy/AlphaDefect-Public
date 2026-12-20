using System.Reflection;
using System.Reflection.Emit;
using System.Runtime.CompilerServices;
using HarmonyLib;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Runs;

namespace Sts2Headless;

internal static class HookStorage
{
    // An iterator owns its buffer until its own Dispose. A slot uses weak references while
    // active: on abandoned traversals the iterator and its models are collectible as normal.
    sealed class Slot
    {
        public readonly WeakReference<object> Owner = new(null!);
        public readonly WeakReference<List<AbstractModel>> List = new(null!);
        public List<AbstractModel>? Free = new(96);
    }

    [ThreadStatic] static Slot?[]? _buffers;
    [ThreadStatic] static object? _epoch;
    static volatile object _current = new();

    // A suspended callback may own a rented list. A fork or rewind gives it
    // exclusive ownership forever. It must never re-enter another timeline's pool.
    internal static void Invalidate() => _current = new();

    public static void Install(Harmony h, Assembly lib)
    {
        foreach (var method in new[] {
            AccessTools.DeclaredMethod(typeof(CombatState), "IterateHookListeners", Type.EmptyTypes),
            AccessTools.DeclaredMethod(typeof(RunState), "IterateHookListeners", new[] { typeof(ICombatState) }) })
        {
            var type = method?.GetCustomAttribute<IteratorStateMachineAttribute>()?.StateMachineType;
            if (type == null || !typeof(IDisposable).IsAssignableFrom(type)) continue;
            var dispose = type.GetInterfaceMap(typeof(IDisposable)).TargetMethods.Single();
            var move = AccessTools.DeclaredMethod(type,"MoveNext");
            if (move == null || Harmony.GetPatchInfo(dispose) is { Owners.Count: > 0 }) continue;
            h.Patch(dispose, postfix:new HarmonyMethod(typeof(HookStorage),nameof(Return)));
            h.Patch(move, transpiler:new HarmonyMethod(typeof(HookStorage),nameof(Replace)) { priority = Priority.Last });
        }
    }

    static IEnumerable<CodeInstruction> Replace(IEnumerable<CodeInstruction> input)
    {
        var il = input.ToList();
        var ctor = typeof(List<AbstractModel>).GetConstructor(new[] { typeof(int) })!;
        var sites = il.Where(i => i.opcode == OpCodes.Newobj && Equals(i.operand,ctor)).ToArray();
        if (sites.Length == 1)
        {
            var c = sites[0];
            il.Insert(il.IndexOf(c),new CodeInstruction(OpCodes.Ldarg_0).MoveLabelsFrom(c).MoveBlocksFrom(c));
            c.opcode = OpCodes.Call;
            c.operand = AccessTools.DeclaredMethod(typeof(HookStorage), nameof(Rent));
            if (RunnerOptimizations.Audit) Console.Error.WriteLine("[runner-audit] hook-list rent site");
        }
        return il;
    }

    static List<AbstractModel> Rent(int n,object owner)
    {
        var current = _current;
        if (!ReferenceEquals(_epoch, current))
        {
            _buffers = null;
            _epoch = current;
        }
        var buffers = _buffers ??= new Slot?[6];
        for (int i = 0; i < buffers.Length; i++)
        {
            var slot = buffers[i] ??= new();
            var storage = slot.Free;
            if (storage == null)
            {
                if (slot.Owner.TryGetTarget(out _)) continue;
                storage = new(n);
            }
            storage.EnsureCapacity(n);
            slot.Free = null;
            slot.Owner.SetTarget(owner);
            slot.List.SetTarget(storage);
            return storage;
        }
        return new(n);
    }

    static void Return(object __instance)
    {
        if (_buffers == null || !ReferenceEquals(_epoch, _current)) return;
        foreach (var b in _buffers)
        {
            if (b == null) break;
            if (b.Free != null || !b.Owner.TryGetTarget(out var owner) || !ReferenceEquals(owner,__instance))
                continue;
            if (b.List.TryGetTarget(out var storage) && storage.Capacity <= 1024)
            {
                storage.Clear();
                b.Free = storage;
            }
            else b.Free = new(96);
            return;
        }
    }
}
