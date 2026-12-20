using System.Collections.Concurrent;
using System.Reflection;
using System.Runtime.CompilerServices;
using HarmonyLib;
using MegaCrit.Sts2.Core.Models;
using MinionLib.Component;
using MinionLib.Component.Interfaces;
using shadowversebydmod.Scripts.Utils;

namespace Sts2Headless;

// Only for the versions pinned in RunnerOptimizations. MinionLib dispatches
// five phases even when the card has an empty list and empty handler.
// Cache dispatch metadata, never component instances or previous decisions.
internal static class EmptyEvents
{
    const BindingFlags Instance = BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance;
    static readonly Type Card = typeof(ComponentsCardModel);
    static readonly string[] Names =
    [
        "AfterCardChangedPilesLate", "BeforePowerAmountChanged",
        "AfterPowerAmountChanged", "BeforeDamageReceived", "AfterDamageReceived",
        "AfterDamageReceivedLate", "BeforeBlockGained", "AfterBlockGained",
        "AfterCurrentHpChanged", "AfterCardDrawn", "AfterCardDrawnEarly",
        "AfterCardPlayedLate"
    ];
    sealed record Check(MethodInfo Dispatch, MethodInfo Core, MethodInfo Phased);
    static readonly List<Check> Checks = new();
    static readonly ConcurrentDictionary<Type,int> CardMask = new();
    static AccessTools.FieldRef<ComponentsCardModel, List<ICardComponent>?> _parts = null!;

    static bool Stock(MethodBase? method) =>
        method != null && Harmony.GetPatchInfo(method) is not { Owners.Count: > 0 };

    static bool Empty(MethodInfo method)
    {
        // Only accept the base method body "return Task.CompletedTask".
        var bytes=method.GetMethodBody()?.GetILAsByteArray();
        return bytes is [0x28,_,_,_,_,0x2a] && method.Module.ResolveMethod(BitConverter.ToInt32(bytes,1))
            == typeof(Task).GetProperty(nameof(Task.CompletedTask))!.GetMethod;
    }

    internal static void Install(Harmony h, Assembly assembly)
    {
        if (!RunnerOptimizations.Enabled || Environment.GetEnvironmentVariable("STS2_NO_EMPTY_COMPONENTS") != null) return;
        var field=AccessTools.DeclaredField(Card,"_components");
        if (field?.FieldType!=typeof(List<ICardComponent>) ||
            !Stock(AccessTools.DeclaredPropertyGetter(Card,"Components")) ||
            !Stock(AccessTools.DeclaredMethod(Card,"EnsureComponentsInitialized"))) return;
        _parts=AccessTools.FieldRefAccess<ComponentsCardModel,List<ICardComponent>?>(field);
        var cardMethods=Card.GetMethods(Instance|BindingFlags.DeclaredOnly);
        foreach (string name in Names)
        {
            MethodInfo? Pick(MethodInfo[] methods, string key, bool visible) =>
                methods.SingleOrDefault(m => m.Name==key && m.IsPublic==visible && m.ReturnType==typeof(Task));
            var entry=Pick(cardMethods,name,true);
            var core=Pick(cardMethods,name,false);
            var phased=Pick(cardMethods,name+"Phased",false);
            if (entry is not { IsFinal:true } || core==null || phased==null) continue;
            var state=entry.GetCustomAttribute<AsyncStateMachineAttribute>()?.StateMachineType;
            if (state==null || !Stock(AccessTools.DeclaredMethod(state,"MoveNext")) ||
                !new[]{entry,core,phased}.All(Stock) || !Empty(core)) continue;
            Checks.Add(new(entry,core,phased));
        }
        // A constant bit in each entry avoids repeated reflection in hot code.
        for (int i=0;i<Checks.Count;i++)
            h.Patch(Checks[i].Dispatch,prefix:new HarmonyMethod(typeof(EmptyEvents),"Pass"+i));
        Console.Error.WriteLine("[runner] Empty component method checks: "+string.Join(",",Checks.Select(x=>x.Dispatch.Name)));
    }

    static bool Known(Type t) => t.Assembly==Card.Assembly || t.Assembly==typeof(EndTurnRepeatHelper).Assembly;

    // A shadowing member in any intermediate type is sufficient to veto.
    static int CardBits(Type type)
    {
        if (!Known(type)) return 0;
        int mask=(1<<Checks.Count)-1;
        for (var t=type;t!=Card;t=t.BaseType)
        {
            if (t==null || !Known(t)) return 0;
            foreach (var m in t.GetMethods(Instance|BindingFlags.DeclaredOnly))
                for (int i=0;i<Checks.Count;i++)
                    if (m.Name==Checks[i].Phased.Name || m.Name==Checks[i].Core.Name) mask &= ~(1<<i);
        }
        return mask;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static bool Pass(ComponentsCardModel model, int bit, ref Task result)
    {
        if (_parts(model) is not {Count:0} ||
            (CardMask.GetOrAdd(model.GetType(),CardBits)&bit)==0) return true;
        result=Task.CompletedTask;
        return false;
    }
    static bool Pass0(ComponentsCardModel __instance, ref Task __result) => Pass(__instance, 1<<0, ref __result);
    static bool Pass1(ComponentsCardModel __instance, ref Task __result) => Pass(__instance, 1<<1, ref __result);
    static bool Pass2(ComponentsCardModel __instance, ref Task __result) => Pass(__instance, 1<<2, ref __result);
    static bool Pass3(ComponentsCardModel __instance, ref Task __result) => Pass(__instance, 1<<3, ref __result);
    static bool Pass4(ComponentsCardModel __instance, ref Task __result) => Pass(__instance, 1<<4, ref __result);
    static bool Pass5(ComponentsCardModel __instance, ref Task __result) => Pass(__instance, 1<<5, ref __result);
    static bool Pass6(ComponentsCardModel __instance, ref Task __result) => Pass(__instance, 1<<6, ref __result);
    static bool Pass7(ComponentsCardModel __instance, ref Task __result) => Pass(__instance, 1<<7, ref __result);
    static bool Pass8(ComponentsCardModel __instance, ref Task __result) => Pass(__instance, 1<<8, ref __result);
    static bool Pass9(ComponentsCardModel __instance, ref Task __result) => Pass(__instance, 1<<9, ref __result);
    static bool Pass10(ComponentsCardModel __instance, ref Task __result) => Pass(__instance, 1<<10, ref __result);
    static bool Pass11(ComponentsCardModel __instance, ref Task __result) => Pass(__instance, 1<<11, ref __result);
}
