using System.Reflection;
using System.Reflection.Emit;
using System.Runtime.CompilerServices;
using HarmonyLib;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Hooks;
using MegaCrit.Sts2.Core.Models;

namespace Sts2Headless;

// On this exact build a few synchronous queries call pure, inherited
// identities on almost every listener. Only compact an already-complete
// stream taken by Observation in a read-only frame. No Task hooks.
internal static class PreviewSlots
{
    const int RunSlots = 4;
    const int Direct = 6;
    static readonly string[] Slots = [
        "ModifyDamageAdditive", "ModifyDamageMultiplicative", "ModifyDamageMultiplicativeLate", "ModifyDamageCap",
        "TryModifyEnergyCostInCombat", "TryModifyEnergyCostInCombatLate", "TryModifyKeywordsInCombat",
        "ShouldPlay", "ModifyCardPlayCount", "ShouldAllowHitting", "ModifyBlockAdditive","ModifyBlockMultiplicative"
    ];
    static readonly Dictionary<string, int[]> Queries = new()
    {
        ["ModifyDamageInternal"] = [0,1,2,3],
        ["ModifyEnergyCostInCombat"] = [4,5],
        ["ModifyKeywordsInCombat"] = [6],
        ["ShouldPlay"] = [7],
        ["ModifyCardPlayCount"] = [8],
        ["ShouldAllowHitting"] = [9],
        ["ModifyBlock"] = [10,11],
    };
    static readonly MethodInfo[] Bases = Slots.Select(s=>AccessTools.DeclaredMethod(typeof(AbstractModel),s)).ToArray();
    static readonly bool Audit = Environment.GetEnvironmentVariable("STS2_CHECK_PREVIEW_SLOTS") != null;
    static readonly long[] Checks = new long[Slots.Length], Total = new long[Slots.Length], Kept = new long[Slots.Length];
    static ulong[] Words = [];
    static readonly int[] Positions = new int[Slots.Length];
    static readonly Dictionary<MethodBase,int[]> Sites = new();
    static bool _ready;
    [ThreadStatic] static Dictionary<Type,int>? _known;

    internal static void Install(Harmony h, Assembly lib)
    {
        if (Environment.GetEnvironmentVariable("STS2_NO_PREVIEW_SLOTS") != null) return;
        var index = lib.GetType("STS2RitsuLib.Performance.ModelHookIndex");
        if (index == null ||
            AccessTools.DeclaredField(index,"DetouredHookWords")?.GetValue(null) is not ulong[] words ||
            AccessTools.DeclaredField(index,"HookSlots")?.GetValue(null) is not Dictionary<MethodInfo,int> hooks) return;
        Words = words;
        var iter = AccessTools.DeclaredMethod(typeof(Hook),"IterateCombatHookListeners");
        var state = iter?.GetCustomAttribute<IteratorStateMachineAttribute>()?.StateMachineType;
        var next = state == null ? null : AccessTools.DeclaredMethod(state,"MoveNext");
        if (iter == null || next == null || Harmony.GetPatchInfo(iter) is { Owners.Count: > 0 } ||
            Harmony.GetPatchInfo(next) is { Owners.Count: > 0 }) return;
        for(int i=0;i<Slots.Length;i++)
        {
            var method = Bases[i];
            if(method == null || !method.IsVirtual || !hooks.TryGetValue(method, out var slot) ||
                slot < 0 || slot/64 >= words.Length || Harmony.GetPatchInfo(method) is { Owners.Count: > 0 })
                Positions[i] = -1;
            else Positions[i] = slot;
        }
        foreach (var (name,mask) in Queries)
        {
            var method = AccessTools.DeclaredMethod(typeof(Hook),name);
            if (method == null || !method.IsStatic || !mask.Any(Safe)) continue;
            Sites.Add(method,mask);
            var patch = new HarmonyMethod(typeof(PreviewSlots),nameof(Attach)){priority=Priority.Last};
            if (Harmony.GetPatchInfo(method) is { } info)
                patch.after = info.Transpilers.Select(p=>p.owner).Where(s=>s!=h.Id).Distinct().ToArray();
            h.Patch(method,transpiler:patch);
        }
        _ready = true;
        Console.Error.WriteLine($"[runner] Read-only scalar preview dispatch {Sites.Count} queries {string.Join(',',Enumerable.Range(0,Slots.Length).Where(Safe))}");
        if(Audit) AppDomain.CurrentDomain.ProcessExit+=(_,_)=>{
            for(int i=0;i<Slots.Length;i++)
                Console.Error.WriteLine($"[study] {Slots[i]} checked {Checks[i]} full {Total[i]} used {Kept[i]}");
        };
    }

    static bool Safe(int i)
    {
        int p = Positions[i];
        return p>=0 && (Volatile.Read(ref Words[p/64]) & (1UL<<(p%64)))==0;
    }

    // Insert directly before each enumerator acquisition. Preserve native
    // enumeration and mod order whenever the argument shape is unexpected.
    static IEnumerable<CodeInstruction> Attach(IEnumerable<CodeInstruction> input, MethodBase original)
    {
        var il = input.ToList();
        if(!Sites.TryGetValue(original,out var mask))return il;
        var acquire = AccessTools.DeclaredMethod(typeof(IEnumerable<AbstractModel>),"GetEnumerator");
        var get = il.Select((v,j)=>(v,j)).Where(pair=>pair.v.Calls(acquire)).Select(pair=>pair.j).ToArray();
        var calls = il.Select((v,j)=>(v,j)).Where(pair=>pair.v.operand is MethodInfo m && m.DeclaringType==typeof(AbstractModel)
                       && m.IsVirtual && pair.v.Calls(m)).ToArray();
        if (get.Length!=mask.Length || calls.Length!=mask.Length) return il;
        for(int n=0;n<mask.Length;n++)
        {
            if(get[n]>=calls[n].j || (n>0 && get[n]<calls[n-1].j) || !calls[n].v.Calls(Bases[mask[n]]) ||
               il[get[n]].labels.Count!=0 || il[get[n]].blocks.Count!=0) return il;
        }
        for(int n=mask.Length-1;n>=0;n--)
        {
            int i=mask[n];
            if(!Safe(i)) continue;
            il.InsertRange(get[n],[
                new CodeInstruction(OpCodes.Ldarg_0),
                new CodeInstruction(i<RunSlots?OpCodes.Ldarg_1:OpCodes.Ldnull),
                new CodeInstruction(OpCodes.Ldc_I4,i),
                new CodeInstruction(OpCodes.Call,AccessTools.DeclaredMethod(typeof(PreviewSlots),nameof(View)))]);
        }
        if (RunnerOptimizations.Audit)
            Console.Error.WriteLine($"[runner-audit] query={original.Name} sites={mask.Count(Safe)}");
        return il;
    }

    static int Classify(Type t)
    {
        var known=_known??=new(512);
        if (known.TryGetValue(t,out int cached))return cached;
        int mask=0;
        if(!t.IsClass || t.Assembly.IsDynamic) return -1;
        // Count every override, including overrides on intermediate classes.
        // Flags for hidden members are conservative.
        for(Type? current=t; current!=null && current!=typeof(AbstractModel);current=current.BaseType)
        {
            foreach(var m in current.GetMethods(BindingFlags.DeclaredOnly|BindingFlags.Instance|BindingFlags.Public|BindingFlags.NonPublic))
            {
                if(!m.IsVirtual)continue;
                int slot=Array.IndexOf(Bases,m.GetBaseDefinition());
                if(slot>=0)mask|=1<<slot;
                int byName=Array.IndexOf(Slots,m.Name);
                if(byName>=0)mask|=1<<byName;
            }
        }
        known[t]=mask;
        return mask;
    }

    // Keys are unique completed native traversals. A cleared frame cannot
    // keep a previous run or any of its listeners reachable through this table.
    internal sealed class Projection(List<AbstractModel> all)
    {
        internal bool Matches(List<AbstractModel> src) => ReferenceEquals(src,all);
        readonly List<AbstractModel>?[] _active = new List<AbstractModel>?[Slots.Length];
        int[]? _types;
        internal List<AbstractModel> Filter(int slot)
        {
            if(_active[slot] is { } cached)return cached;
            if(_types==null)
            {
                var t=new int[all.Count];
                for(int i=0;i<t.Length;i++) t[i]=Classify(all[i].GetType());
                _types=t;
            }
            var live=new List<AbstractModel>(4);
            for(int i=0;i<_types.Length;i++)
                if((_types[i] & (1<<slot))!=0)live.Add(all[i]);
            _active[slot]=live;
            return live;
        }
    }

    static IEnumerable<AbstractModel> View(IEnumerable<AbstractModel> original,object primary,object? secondary,int slot)
    {
        if (!_ready || !Observation.Frozen || !RunnerOptimizations.FullList() || !Safe(slot) ||
            (slot>=RunSlots && slot!=Direct && CombatManager.Instance.ShouldSkipCombatEffect) ||
            Observation.CompletedPreview(primary,secondary) is not {Count:>3} all) return original;
        var active = Observation.PreviewProjection(all, slot < RunSlots).Filter(slot);
        if(Audit)
        {
            if(!original.SequenceEqual(all,ReferenceEqualityComparer.Instance)) throw new InvalidDataException("preview sequence "+slot);
            if(!all.Where(m=>(Classify(m.GetType())&(1<<slot))!=0).SequenceEqual(active,ReferenceEqualityComparer.Instance))
                throw new InvalidDataException("preview active "+slot);
            Checks[slot]++;Total[slot]+=all.Count;Kept[slot]+=active.Count;
        }
        return active;
    }
}

public sealed partial class Observation
{
    internal static PreviewSlots.Projection PreviewProjection(List<AbstractModel> all,bool run)
    {
        var live=Memo!;
        ref var view=ref (run ? ref live.ProjectedRun : ref live.ProjectedCombat);
        if(view==null || !view.Matches(all))view=new PreviewSlots.Projection(all);
        return view;
    }
    internal static List<AbstractModel>? CompletedPreview(object a,object? b)
    {
        if(Memo is { } m && m.HookListeners.TryGetValue((a,b),out var complete))return complete;
        return null;
    }
}
