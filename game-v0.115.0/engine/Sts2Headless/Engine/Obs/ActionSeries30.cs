using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.ValueProps;
using shadowversebydmod.Scripts.Cards.CardCraft.Elfin;
using shadowversebydmod.Scripts.Cards.CardCraft.Havencraft;
using shadowversebydmod.Scripts.Cards.CardInterface;
using shadowversebydmod.Scripts.Utils;
using shadowversebydmod.Scripts.Cards.CardCraft.Abysscraft;
using shadowversebydmod.Scripts.Cards.CardCraft.Dragoncraft;
using shadowversebydmod.Scripts.Cards.CardCraft.Swordcraft;
using MP = MegaCrit.Sts2.Core.Models.Powers;

namespace Sts2Headless;

public sealed partial class Observation
{
    static bool KeepEvolution30(ShadowverseCard c) =>
        c.IsSuperEvolved && c.Enchantment is shadowversebydmod.Scripts.Enchants.UndyingLove;

    // Repeated play still triggers block and relics even when the first
    // attack consumed the current upgrade or its applicable counter.
    static float HitTotal30(CardModel c, float hits, int plays)
    {
        if (!V30 || plays <= 1 || c is not CupitanIridescentArcher bow) return hits * plays;
        if (!KeepEvolution30(bow)) return hits;
        // Super is reset after the first double sequence even if the
        // enchantment preserved the evolution. Subsequent plays fire once.
        return hits + hits * (plays - 1) / (Ready30(c, SuperSkyBoundVariable.Key) ? 2 : 1);
    }
    // Vigor lasts for a full AttackCommand (including every multi-hit
    // strike), but not the next command of the very same card play.
    static bool SpentBurst30(CardModel c) => V30 && c is CupitanIridescentArcher &&
        Ready30(c, SuperSkyBoundVariable.Key) && c.Owner.Creature.HasPower<MP.VigorPower>();

    static float BurstTotal30(CardModel c, Creature f, float pd, float hits, int plays)
    {
        float n = HitTotal30(c, hits, plays);
        if (!SpentBurst30(c) || n == 0) return pd * n;
        float next = SeriesDamage30(c, f, c.DynamicVars.Damage.BaseValue, true, spentVigor: true);
        return pd * (hits / 2) + next * (n - hits / 2);
    }

    static float BurstHpLoss30(CardModel c, Creature f, float pd, float hits, int plays)
    {
        int n = (int)HitTotal30(c, hits, plays);
        if (!SpentBurst30(c) || n == 0) return FoeHpLoss(f, c, pd, n, f.Block);
        float next = SeriesDamage30(c, f, c.DynamicVars.Damage.BaseValue, true, spentVigor: true);
        var line = new List<Hit>(n);
        for (int i = 0; i < n; i++) line.Add(new(i < hits / 2 ? pd : next, true, ValueProp.Move, c.Owner.Creature, c));
        return SeqHpLoss(f, line);
    }

    static int BlockPlays30(CardModel c, int plays)
    {
        if (!V30 || plays <= 1) return plays;
        if (c is ManamelSuperCutest girl && !KeepEvolution30(girl)) return girl.IsUpgraded ? 1 : 0;
        if (c is GuardOfTheMachinatree)
            return Math.Min(plays, c.Owner.PlayerCombatState!.DiscardPile.Cards.Count(DiscardAttackOrPowerReturnHelper.IsCandidate));
        return plays;
    }

    static float BlockSeries30(CardModel c, float pb, int plays)
    {
        if (plays <= 1 || !V30 || c is not PecorinePeckishPrincess || !Ready30(c, SkyBoundVariable.Key2))
            return 0;
        var self = c.Owner.Creature;
        int step = AppliedPower30<PecorinePeckishPrincessTemporaryDexterityPower>(
            self, self, c.DynamicVars["DexterityPower"].IntValue, c);
        // Only the second play benefits from the first temporary Dexterity.
        // Re-run multiplicative hooks (including Frail) on the increased base.
        var listeners = self.CombatState!.IterateHookListeners().Where(x => x is not MP.StretchPower).ToArray();
        float sum = 0;
        for (int r = 1; r < plays; r++)
        {
            decimal val = c.DynamicVars.Block.BaseValue;
            if (c.Enchantment is { } e) { val += e.EnchantBlockAdditive(val); val *= e.EnchantBlockMultiplicative(val); }
            val += r * step;
            foreach (var l in listeners) val += l.ModifyBlockAdditive(self, val, ValueProp.Move, c, null);
            foreach (var l in listeners) val *= l.ModifyBlockMultiplicative(self, val, ValueProp.Move, c, null);
            sum += (float)decimal.Floor(Math.Max(0, val)) - PbNoStretch(c, pb);
        }
        return sum;
    }

    static int Graveyard30(CardModel c) =>
        c.Owner.Creature.GetPower<shadowversebydmod.Scripts.Powers.GraveyardPower>()?.Amount ??
        shadowversebydmod.Scripts.Powers.GraveyardPower.CountFinishedNonAutoPlay(c.Owner, MegaCrit.Sts2.Core.Combat.CombatManager.Instance.History);

    static decimal MegBase30(MegGirlNextDoor c)
    {
        decimal printed = c.DynamicVars.Damage.BaseValue;
        if (c.IsSuperEvolved) return printed;
        if (Ready30(c, SkyBoundVariable.Key)) return printed + (!c.IsUpgraded && c.IsUpgradable ? 10 : 5);
        return printed;
    }

    // Most cards deal the same damage every hit. Only construct sequences
    // when the base amount, targeting or the number of strikes changes.
    static bool MixedHits30(CardModel c, int plays) => V30 && c switch
    {
        shadowversebydmod.Scripts.Cards.CardCraft.Runecraft.DeltaCannon => plays > 1,
        TweyenDarkHuntress => Ready30(c, SuperSkyBoundVariable.Key),
        LadicaTheStoneclaw => CountFairy31(c) > 0,
        WhirlwindRhinoceroach => plays > 1,
        DamianDrillarmBrawler => Machine31(c),
        QuietEncouragement => Combo30(c) + plays - 1 >= 3,
        MegGirlNextDoor m => plays > 1 && !KeepEvolution30(m) && (m.IsSuperEvolved || Ready30(c, SkyBoundVariable.Key)),
        ShinobuMausoleumMedium => plays > 1 && Ready30(c, SkyBoundVariable.Key2),
        CometDrive or DemonicSalvationInfinity => plays > 1,
        IoEnchantingEducator => (plays > 1 || Ready30(c, SkyBoundVariable.Key2)) && c.Owner.Creature.HasPower<MP.VigorPower>(),
        _ => false
    };

    static void AddStrikes30(CardModel c, Creature f, Creature? target, int r, List<Hit> line)
    {
        var self = c.Owner.Creature;
        void Strike(decimal basis, decimal buff = 0, bool mark = false, bool vulnerable = false) =>
            line.Add(new(SeriesDamage30(c, f, basis, true, buff, mark, vulnerable: vulnerable, spentVigor: line.Count != 0), true, ValueProp.Move, self, c));
        switch (c)
        {
            case shadowversebydmod.Scripts.Cards.CardCraft.Runecraft.DeltaCannon cannon:
                Strike(c.DynamicVars.Damage.BaseValue - (r > 0 && cannon.IsSuperEvolved && !KeepEvolution30(cannon) ? 4 : 0));
                break;
            case WhirlwindRhinoceroach:
                Strike(c.DynamicVars.CalculatedDamage.Calculate(f) + (c.IsUpgraded ? 3 : 2) * r);
                break;
            case LadicaTheStoneclaw:
                if (f == target) Strike(c.DynamicVars.Damage.BaseValue);
                Strike(c.DynamicVars["FairyDamage"].BaseValue);
                break;
            case DamianDrillarmBrawler:
                if (f == target) Strike(c.DynamicVars.Damage.BaseValue);
                Strike(c.DynamicVars.ExtraDamage.BaseValue * shadowversebydmod.Scripts.Utils.MachinaAttackPlayedThisTurn.GetCount(c.Owner));
                break;
            case TweyenDarkHuntress tweyen:
                int buff = Ready30(c, SkyBoundVariable.Key) ? AppliedPower30<MP.StrengthPower>(self, self, 1, c) : 0;
                decimal baseDmg = c.DynamicVars.Damage.BaseValue - (r > 0 && tweyen.IsSuperEvolved && !KeepEvolution30(tweyen) ? 2 : 0);
                Strike(baseDmg, buff, r > 0 && target == f);
                if (target == f && SeqHpLoss(f, line) < f.CurrentHp)
                    Strike(baseDmg, buff, true);
                break;
            case QuietEncouragement:
                Strike(c.DynamicVars.Damage.BaseValue);
                int combo = Combo30(c) + r;
                if (combo >= 3) Strike(c.DynamicVars["Combo3Damage"].BaseValue);
                if (combo >= 6) Strike(c.DynamicVars["Combo6Damage"].BaseValue);
                break;
            case MegGirlNextDoor m:
                Strike(MegBase30(m) - (r > 0 ? 5 : 0));
                break;
            case ShinobuMausoleumMedium:
                Strike(Graveyard30(c) + r);
                break;
            case CometDrive comet:
                int perCard = c.DynamicVars["DamageIncrease"].IntValue;
                if (r > 0 && comet.IsSuperEvolved && !KeepEvolution30(comet)) perCard--;
                Strike(c.DynamicVars.Damage.BaseValue + perCard * UpgradedOthers30(c));
                break;
            case IoEnchantingEducator:
                Strike(c.DynamicVars.Damage.BaseValue);
                if (Ready30(c, SkyBoundVariable.Key2)) Strike(c.DynamicVars.Damage.BaseValue);
                break;
            case DemonicSalvationInfinity demonic:
                Strike(c.DynamicVars.Damage.BaseValue - (r > 0 && demonic.IsSuperEvolved && !KeepEvolution30(demonic) ? 6 : 0),
                    vulnerable: r > f.GetPowerAmount<MP.ArtifactPower>());
                break;
        }
    }

    static float EffectiveHit30(CardModel card, Creature f, int plays, float pd, float hits)
    {
        if (hits <= 0) return pd;
        if (SpentBurst30(card))
        {
            float total = HitTotal30(card, hits, plays);
            return BurstTotal30(card, f, pd, hits, plays) / Math.Max(1f, total);
        }
        if (!MixedHits30(card, plays)) return pd;
        var line = new List<Hit>(3 * plays);
        for (int r = 0; r < plays; r++) AddStrikes30(card, f, f, r, line);
        return line.Sum(h => h.Dmg) / (plays * hits);
    }

    // Candidate 4 is the highest hit, 5 the number of hits to the primary
    // target per play, 6 the sum before block, 7 the number killed. Resolve
    // different hit amounts individually when applying block and HP caps.
    static void ResolvePublicSeries30(CardModel c, Creature? target, Player me, Dictionary<Creature, float>? lost,
        ref float peak, ref float count, ref float total, ref float dead, ref List<Creature>? killed)
    {
        var cs = me.Creature.CombatState!;
        if (c is ViraLuminousPrimalKnight && target != null)
        {
            if (HavencraftExecuteHelper.CanExecute(target, c.DynamicVars["ExecuteThreshold"].IntValue, me.Creature)
                && ReviveHp29(target) == 0 && MegaCrit.Sts2.Core.Hooks.Hook.ShouldDie(cs.RunState, cs, target, out _)
                && MegaCrit.Sts2.Core.Hooks.Hook.ShouldCreatureBeRemovedFromCombatAfterDeath(cs, target))
            {
                killed = new() { target };
                dead = 1;
                if (lost != null) lost[target] = target.CurrentHp;
            }
            return;
        }
        if (c is not (shadowversebydmod.Scripts.Cards.CardCraft.Runecraft.DeltaCannon or TweyenDarkHuntress or QuietEncouragement or ShinobuMausoleumMedium or MegGirlNextDoor
            or DemonicSalvationInfinity or CometDrive or IoEnchantingEducator or WhirlwindRhinoceroach or LadicaTheStoneclaw or DamianDrillarmBrawler)) return;
        int plays = PlayCount(c, target);
        if (!MixedHits30(c, plays)) return;
        peak = count = total = dead = 0;
        killed = null;
        foreach (var f in Hittable(cs))
        {
            if (!f.IsAlive || (c is MegGirlNextDoor or DemonicSalvationInfinity or IoEnchantingEducator or CometDrive or WhirlwindRhinoceroach && f != target)) continue;
            var line = new List<Hit>(3 * plays);
            for (int r = 0; r < plays; r++)
            {
                AddStrikes30(c, f, target, r, line);
                if (r == 0) count = Math.Max(count, line.Count);
            }
            float damage = SeqHpLoss(f, line);
            if (lost != null) lost[f] = damage;
            foreach (var hit in line) { peak = Math.Max(peak, hit.Dmg); total += hit.Dmg; }
            if (damage >= f.CurrentHp) (killed ??= new()).Add(f);
        }
        dead = killed?.Count ?? 0;
    }
}
