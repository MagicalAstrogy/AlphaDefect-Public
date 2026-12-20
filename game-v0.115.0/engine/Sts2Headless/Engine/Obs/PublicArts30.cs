using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.ValueProps;
using shadowversebydmod.Scripts.Cards.CardCraft.Abysscraft;
using shadowversebydmod.Scripts.Cards.CardCraft.Dragoncraft;
using shadowversebydmod.Scripts.Cards.CardCraft.Elfin;
using shadowversebydmod.Scripts.Cards.CardCraft.Havencraft;
using shadowversebydmod.Scripts.Cards.CardCraft.Neutral;
using shadowversebydmod.Scripts.Cards.CardCraft.Portalcraft;
using shadowversebydmod.Scripts.Cards.CardCraft.Runecraft;
using shadowversebydmod.Scripts.Cards.CardCraft.Swordcraft;
using shadowversebydmod.Scripts.Cards.CardInterface;
using shadowversebydmod.Scripts.Powers;
using shadowversebydmod.Scripts.Utils;
using SVK = shadowversebydmod.Scripts.Cards.CardKeywords.ShadowverseByd;
using MP = MegaCrit.Sts2.Core.Models.Powers;

namespace Sts2Headless;

public sealed partial class Observation
{
    // V30 card columns 22..27 are three (remaining, ready) pairs. Absence is
    // (0,0), completion (0,1). Do not infer readiness from the first two
    // printed variables, visual glow, or turn number. Counters may reset,
    // be completed by evolution, or differ across copies in the same pile.
    readonly record struct Arts30(int? Sky, int? Super, int? Union)
    {
        public bool SkyReady => Sky is <= 0;
        public bool SuperReady => Super is <= 0;
        public bool UnionReady => Union is <= 0;
        public Arts30 Advance() => new(Sky - 1, Super - 1, Union - 1);
    }

    static bool IsCounter30(string key) =>
        key is SkyBoundVariable.Key or SkyBoundVariable.Key2 or SuperSkyBoundVariable.Key;

    static Arts30 ReadArts30(CardModel c)
    {
        if (c is IIsolatedSkyboundArtProvider legacy)
        {
            var state = legacy.SkyboundCounters;
            return new(state.SkyboundRemaining, state.SuperSkyboundRemaining, null);
        }
        var vars = c.DynamicVars;
        return new(
            c is not SandalphonPrimarchSuccessor { SkyboundArtLost: true } &&
                vars.TryGetValue(SkyBoundVariable.Key, out var a) ? a.IntValue : null,
            vars.TryGetValue(SuperSkyBoundVariable.Key, out var b) ? b.IntValue : null,
            vars.TryGetValue(SkyBoundVariable.Key2, out var u) ? u.IntValue : null);
    }

    static bool OwnBlock30(CardModel c) => c.GainsBlock ||
        V30 && c is FairyTamer or CupitanIridescentArcher or EwiyarWindPersonified
            or ManamelSuperCutest or IllyaQueenOfNight or KyokaPrizePupil or MifuyuSplashDrive
            or DevoteeOfUnkilling or AnthuriaToeTappingTorch or KindlyExecutor
            or OpulentRoseQueen or CongregantOfUnkilling or MotherlyForestdweller;

    static TargetType PreviewTargets30(CardModel c) => !V30 ? c.TargetType : c switch
    {
        LuWohLightPersonified or KarylCattySorceress or AmatazOriginBlader or YuelSocietteDancingDuo
            or ElfTwinsAssault or RoloRone or MiracleOfLove => TargetType.RandomEnemy,
        ThicketOfGnarledHands tree when Accelerated31(tree) => TargetType.RandomEnemy,
        GladeFragrantwoodWard => TargetType.RandomEnemy, // overflow, count the budget only once
        SetusMaishaBladerights => TargetType.AllEnemies,
        ShinobuMausoleumMedium or PecorinePeckishPrincess => TargetType.AllEnemies,
        _ => c.TargetType
    };

    void WritePublicCard30(ShadowverseCard c, CardModel? evolveSource, bool inHand, float hits)
    {
        var art = ReadArts30(c);
        // The native upgrade clone already includes OnUpgrade or OnSuperEvolve.
        // The separate AfterHandCardUpgraded tick happens only after committing
        // an evolution from hand. Project that tick on numbers, never the clone.
        if (evolveSource != null)
        {
            bool discount = c is FloralOffering || c is AbysscraftCorruption && art.Sky == 1;
            art = art.Advance();
            if (art.Sky.HasValue || art.Union.HasValue) _f[10] = 1;
            if (discount) _f[0] = Math.Max(0, _f[0] - 1);
            // Evolution previews are off-pile clones. The attached hand
            // capabilities only apply to the original. Project the publicly
            // visible Pulse / Imposing parity and Enhance energy threshold.
            if (!c.EnergyCost.CostsX && evolveSource.Owner?.PlayerCombatState is { } state)
            {
                var kw = c.GetKeywordsWithSources(KeywordSources.Local);
                if ((Combo30(evolveSource) & 1) != 0)
                {
                    if (kw.Contains(SVK.Pulse))
                        _f[0] = Math.Max(0, _f[0] - (evolveSource.Owner.Creature.HasPower<QueenFairiesTitaniaPower>() ? 2 : 1));
                    if (kw.Contains(SVK.Imposing)) _f[0]++;
                }
                if (kw.Contains(SVK.Enhance))
                {
                    int budget = state.Energy;
                    foreach (var enhancement in c.Components.OfType<shadowversebydmod.Scripts.Components.Enhances.Enhance>())
                        if (enhancement.Cost <= budget && _f[0] < enhancement.Cost) _f[0] = enhancement.Cost;
                }
            }
        }
        _y[0] = Math.Max(0, art.Sky.GetValueOrDefault());
        _y[1] = art.SkyReady ? 1 : 0;
        _y[2] = Math.Max(0, art.Super.GetValueOrDefault());
        _y[3] = art.SuperReady ? 1 : 0;
        _y[4] = Math.Max(0, art.Union.GetValueOrDefault());
        _y[5] = art.UnionReady ? 1 : 0;
        if (!inHand)
        {
            // A deck entry retains its own printed values, never the state
            // of another copy in combat. Zones with cards in this battle can
            // use current public counts. No attack command is executed.
            bool handClone = evolveSource != null && c.Owner?.Creature.CombatState != null &&
                (art.Sky.HasValue || art.Super.HasValue || art.Union.HasValue ||
                 c is WildwoodMatriarch or QuietEncouragement or CometDrive or MonkeyOfParadise
                    or ManamelSuperCutest or AmbushFromAbove or ElderSagebrush or SukunaMightyMalleteer
                    or DwarvenMalletman or BayleLuxglaiveWarrior or SaplingSteward or LycorisBarbsOfPassion
                    or GuardOfTheMachinatree or IrongliderElf or RoboticBagworm or GreenwoodGuardian or AnnihilatingOnslaught or DeltaCannon or BattledoreWoodsmaiden or ChloeWhatAGal
                    or DevoteeOfUnkilling or AnthuriaToeTappingTorch or KrulleHeirToUnkilling
                    or SetusMaishaBladerights or AmatazOriginBlader or YuelSocietteDancingDuo or PrimordialColossus
                    or FrostbornPrincess or MagachiyoBarbedConvict or BeetleWarrior or RainOfArrows
                    or LeafshadeAssassin or LilyCrystalianInnocence or SproutingInitiate
                    or ElfTwinsAssault or WindFairy or RoloRone or ThicketOfGnarledHands
                    or MiracleOfLove or XIIWolfraudHangedMan or WoodlandCleaver or PrudentTanuki
                    or CleftDualFencer or DamianDrillarmBrawler or MechaclawElf or AvatarOfFruition
                    or GladeFragrantwoodWard or LadicaTheStoneclaw or LymagaForestChampion
                    or KindlyExecutor or OpulentRoseQueen or MotherlyForestdweller or CongregantOfUnkilling);
            if (handClone)
            {
                if (c.DynamicVars.TryGetValue("Damage", out var pd) &&
                    pd is MegaCrit.Sts2.Core.Localization.DynamicVars.DamageVar v)
                    _f[16] = SeriesDamage30(c, null, pd.BaseValue, true, props: v.Props);
                if (c.DynamicVars.ContainsKey("Block") && BlockRecalc(c, _ => false) is float guard && guard >= 0)
                    _f[17] = guard;
            }
            VisiblePreview30(c, null, handClone, ref _f[16], ref _f[17], ref hits, evolveSource);
        }
        MechanicCard31(c, evolveSource, inHand, hits);
        switch (c)
        {
            case CupitanIridescentArcher:
                _y[6] = hits;
                _y[7] = hits == 0 ? 0 : art.SuperReady ? 2 : 1;
                return;
            case TweyenDarkHuntress:
                _y[6] = hits;
                _y[7] = art.SuperReady ? 1 : 0; // AoE precedes the aimed strike
                return;
            case EahtaGodOfTheBlade or SeofonStarSwordSovereign:
                _y[6] = c is EahtaGodOfTheBlade ? hits : 0;
                if (c.IsMutable && c.CombatState != null)
                    _y[7] = shadowversebydmod.Scripts.GlobalStates.LimitedProgress.IsConsumed(c) ? 1 : 0;
                return;
            case MirinSamuraiDreamer or SandalphonPrimarchSuccessor or RinoCleansweepArcher
                or WilnasFlamePersonified or InoriTimidDragonmaiden or KayaDraconineBrawler
                or MegGirlNextDoor or LuWohLightPersonified or ChaosLegion or AkinoNobleHeiress
                or IllyaQueenOfNight or IoEnchantingEducator or ShinobuMausoleumMedium
                or PecorinePeckishPrincess or KarylCattySorceress or BunnySlash:
                _y[6] = hits;
                if (c is BunnySlash && (inHand || evolveSource != null) && art.UnionReady)
                    _y[7] = ExtraSlashChoices30(evolveSource ?? c);
                else if (c is IllyaQueenOfNight)
                    _y[7] = art.UnionReady ? c.DynamicVars.Heal.IntValue * (c.IsSuperEvolved ? 2 : 1) : 0;
                else if (c is SandalphonPrimarchSuccessor)
                    _y[7] = art.Sky.HasValue ? c.DynamicVars["SandalphonPrimarchSuccessorPower"].IntValue : 0;
                return;
            case DemonicSalvationInfinity:
                _y[7] = c.DynamicVars["VulnerablePower"].IntValue;
                return;
            case YuiFloweringHealing:
                _y[6] = c.DynamicVars["YuiFloweringHealingPower"].IntValue;
                _y[7] = c.DynamicVars["BufferPower"].IntValue;
                return;
            case KokkoroFaithfulGuide:
                _y[6] = c.DynamicVars["StrengthPower"].IntValue;
                _y[7] = c.DynamicVars["DexterityPower"].IntValue;
                return;
            case ShizuruSisterlySabreur:
                _y[7] = c.DynamicVars["WeakPower"].IntValue;
                return;
            case JunInfernalFortress:
                _y[7] = c.DynamicVars["JunInfernalFortressPower"].IntValue;
                return;
            case LabyristaLabyrinthQueen:
                _y[6] = c.DynamicVars["RallyThreshold"].IntValue;
                _y[7] = c.DynamicVars[c.IsSuperEvolved ? "SuperEvolveDexterity" : "DexterityPower"].IntValue;
                return;
            case AbysscraftCorruption:
                _y[7] = c.DynamicVars["CorruptionCrestPower"].IntValue;
                return;
            case AmethDreamEmissary:
                _y[7] = _f[6]; // guard is optional
                return;
            case WamdusWaterPersonified:
                _y[6] = c.DynamicVars["DexterityCount"].IntValue;
                if (c.IsSuperEvolved) _y[7] = (float)c.DynamicVars.CalculatedDamage.Calculate(null);
                return;
            case GranAndDjeetaValiantSkyfarers or SarenOrphanageMatron:
                _y[6] = hits;
                if (hits == 0) _y[7] = _f[5]; // optional mode
                return;
            case SeofonLeaderOfTheEternals seofon:
                _y[6] = ChangedBySeofon30(seofon, evolveSource);
                return;
            case Alfheimr:
                _y[6] = c.DynamicVars["StrengthPower"].IntValue;
                _y[7] = c.DynamicVars["DexterityPower"].IntValue;
                return;
            default:
                WriteForestFacts30(c, inHand, hits, evolveSource);
                return;
        }
    }

    static bool Ready30(CardModel c, string key) =>
        c.DynamicVars.TryGetValue(key, out var v) && v.BaseValue <= 0;
    static int Combo30(CardModel c) =>
        c.IsMutable && c.CombatState != null ? c.Owner.Creature.GetPower<ComboPower>()?.Amount ?? 0 : 0;
    static int UpgradedOthers30(CardModel c) =>
        c.IsMutable && c.CombatState != null ?
            c.Owner.PlayerCombatState!.Hand.Cards.Count(x => x != c && x.IsUpgraded) : 0;
    static int ExtraSlashChoices30(CardModel c) =>
        c.Owner.PlayerCombatState!.Hand.Cards.Count(x => x != c && (x is AmuletCard || x.Type is CardType.Status or CardType.Curse));
    static int Guardians30(CardModel c) =>
        c.IsMutable && c.CombatState != null ? GreenwoodGuardianPlayedThisCombat.GetCount(c.Owner) : 0;

    // Conditional printed bases are changed BEFORE enchantments, strength,
    // weakness, vulnerability and caps. Tweyen can apply her mark between
    // attacks. Project it with the other multipliers, without editing a power.
    static float SeriesDamage30(CardModel c, Creature? t, decimal amount, bool live,
        decimal extraStrength = 0, bool mark = false, ValueProp props = ValueProp.Move, bool vulnerable = false, bool spentVigor = false)
    {
        if (c.Enchantment is { } e)
        {
            amount += e.EnchantDamageAdditive(amount, props);
            amount *= e.EnchantDamageMultiplicative(amount, props);
        }
        if (!live || c.Owner?.Creature.CombatState is not { } cs)
            return (float)decimal.Floor(Math.Max(0, amount + extraStrength));
        var listeners = DamageListeners(cs);
        var from = c.Owner.Creature;
        amount += extraStrength;
        foreach (var l in listeners)
        {
            if (spentVigor && l is MP.VigorPower p && p.Owner == from) continue;
            amount += l.ModifyDamageAdditive(t, amount, props, from, c, null);
        }
        foreach (var l in listeners) amount *= l.ModifyDamageMultiplicative(t, amount, props, from, c, null);
        if (vulnerable && t != null && !t.HasPower<MP.VulnerablePower>() && t.CanReceivePowers &&
            AppliedPower30<MP.VulnerablePower>(from, t, c.DynamicVars.Vulnerable.BaseValue, c) > 0)
            amount *= VulnMult29(t, from);
        if (mark && t != null && !t.HasPower<TweyenDarkHuntressPower>() && t.CanReceivePowers &&
            t.GetPowerAmount<MP.ArtifactPower>() <= 0 && AppliedPower30<TweyenDarkHuntressPower>(from, t, 1, c) > 0)
            amount *= 1.2m;
        foreach (var l in listeners) amount *= l.ModifyDamageMultiplicativeLate(t, amount, props, from, c, null);
        foreach (var l in listeners) amount = Math.Min(amount, l.ModifyDamageCap(t, props, from, c, null));
        return (float)decimal.Floor(Math.Max(0, Math.Min(amount, OldHtkCap(t))));
    }

    static int AkinoHand30(CardModel c)
    {
        if (!c.IsMutable || c.CombatState is not { } cs) return 0;
        var me = c.Owner;
        var pcs = me.PlayerCombatState!;
        int other = OthersInHand(pcs, c);
        if (!CanDraw(cs, me)) return other;
        int available = pcs.DrawPile.Cards.Count + pcs.DiscardPile.Cards.Count;
        return Math.Max(other, Math.Min(other + Math.Min(available, c.DynamicVars.Cards.IntValue), MaxHandSize(me)));
    }

    static int Food30(CardModel c) => c.IsMutable && c.Owner != null
        ? c.Owner.Relics.Count(r => r is MegaCrit.Sts2.Core.Models.Relics.Strawberry
            or MegaCrit.Sts2.Core.Models.Relics.LastingCandy or MegaCrit.Sts2.Core.Models.Relics.Pear
            or MegaCrit.Sts2.Core.Models.Relics.IceCream or MegaCrit.Sts2.Core.Models.Relics.Mango
            or MegaCrit.Sts2.Core.Models.Relics.VeryHotCocoa or MegaCrit.Sts2.Core.Models.Relics.LoomingFruit
            or MegaCrit.Sts2.Core.Models.Relics.Bread or MegaCrit.Sts2.Core.Models.Relics.DragonFruit
            or MegaCrit.Sts2.Core.Models.Relics.LeesWaffle or MegaCrit.Sts2.Core.Models.Relics.BigMushroom
            or MegaCrit.Sts2.Core.Models.Relics.FakeLeesWaffle or MegaCrit.Sts2.Core.Models.Relics.FakeMango
            or MegaCrit.Sts2.Core.Models.Relics.ChosenCheese or MegaCrit.Sts2.Core.Models.Relics.MeatOnTheBone)
        : 0;

    static int KarylDraws30(CardModel c)
    {
        if (!c.IsMutable || c.CombatState is not { } cs || !CanDraw(cs, c.Owner)) return 0;
        var pcs = c.Owner.PlayerCombatState!;
        var hand = OthersInHand(pcs, c);
        int space = Math.Max(0, MaxHandSize(c.Owner) - Math.Max(0, hand - 1));
        int n = pcs.DrawPile.Cards.Count + pcs.DiscardPile.Cards.Count + (hand > 0 ? 1 : 0);
        // The last drawn skill also damages a random enemy. Do not inspect
        // the top of the pile, choose a discard, or predict skill autoplay.
        if (Ready30(c, SkyBoundVariable.Key2) && pcs.DrawPile.Cards.Any(x => x.Type == CardType.Skill)) return 0;
        if (pcs.DrawPile.Cards.Any(x => x.Type == CardType.Skill) ||
            pcs.DiscardPile.Cards.Any(x => x.Type == CardType.Skill) ||
            pcs.Hand.Cards.Any(x => x != c && x.Type == CardType.Skill))
            n = Math.Min(n, 1);
        return Math.Min(space, n);
    }

    // This predicate checks a friendly, living minion's evolution status.
    // Calling it cannot perform an evolution or create the per-minion entry.
    static readonly Func<SeofonLeaderOfTheEternals, Creature, bool, bool>? SeofonMayEvolve30 =
        typeof(SeofonLeaderOfTheEternals).GetMethod("CanEvolveMinion", PrivateInstance)
        ?.CreateDelegate<Func<SeofonLeaderOfTheEternals, Creature, bool, bool>>();

    static int ChangedBySeofon30(SeofonLeaderOfTheEternals c, CardModel? from)
    {
        var original = from ?? c;
        if (!original.IsMutable || original.CombatState == null) return 0;
        var a = ReadArts30(c);
        if (from != null) a = a.Advance();
        if (!a.SkyReady && !a.SuperReady) return 0;
        var pcs = original.Owner.PlayerCombatState!;
        int n = 0;
        foreach (var x in pcs.Hand.Cards)
            if (x != original && ((a.SkyReady && !x.IsUpgraded && x.IsUpgradable) ||
                (a.SuperReady && x is ShadowverseCard { IsSuperEvolved: false }))) n++;
        if (SeofonMayEvolve30 != null)
            foreach (var x in pcs.Pets)
                if ((a.SkyReady && SeofonMayEvolve30(c, x, false)) ||
                    (a.SuperReady && SeofonMayEvolve30(c, x, true))) n++;
        return n;
    }

    static void VisiblePreview30(ShadowverseCard c, Creature? target, bool live, ref float dmg, ref float block, ref float hits, CardModel? from = null)
    {
        var original = from ?? c;
        bool Ready(string key) => from == null ? Ready30(c, key) :
            c.DynamicVars.TryGetValue(key, out var v) && v.BaseValue <= 1;
        switch (c)
        {
            case GreenwoodGuardian:
                if (Guardians30(original) >= 3)
                    block = Math.Max(0, block) + ExtraGuard32(c, live, false);
                break;
            case AnnihilatingOnslaught:
                dmg = Onslaught32(c, original, target, live);
                hits = 1;
                break;
            case ElfTwinsAssault:
                int other = Outsiders31(original);
                if (other <= 0) dmg = hits = 0;
                else
                {
                    hits = ModHits(original, 2);
                    dmg = SeriesDamage30(c, target, c.DynamicVars.Damage.BaseValue * other, live);
                }
                break;
            case RoloRone:
                int nUp = UpgradedOthers30(original);
                if (nUp <= 0) dmg = hits = 0;
                else hits = ModHits(original, nUp);
                break;
            case WindFairy:
                if (Accelerated31(c)) dmg = hits = 0;
                else hits = ModHits(original, 2);
                break;
            case LymagaForestChampion when Accelerated31(c):
            case AvatarOfFruition when !Tree31(c, original):
            case MechaclawElf when !Machine31(original):
            case DamianDrillarmBrawler when !Machine31(original):
            case CleftDualFencer when Combo30(original) < 3:
                dmg = hits = 0;
                break;
            case PrudentTanuki when Accelerated31(c):
                block = 0;
                break;
            case ThicketOfGnarledHands:
                // Full mode splits an unknown budget between damage and
                // guard. Put the public range on card, no guaranteed kill.
                block = 0;
                if (!Accelerated31(c)) dmg = hits = 0;
                break;
            case XIIWolfraudHangedMan:
                if (Enhanced31(original, 3)) block = 0;
                else if (Combo30(original) >= 4) block *= 2;
                break;
            case MiracleOfLove:
                if (!Enhanced31(original, 2)) dmg = block = hits = 0;
                else if (Combo30(original) >= 3)
                {
                    dmg = SeriesDamage30(c, target, c.DynamicVars.Damage.BaseValue * 2, live);
                    block = live ? BlockRecalc(c, _ => false, c.DynamicVars.Block.IntValue) : 2 * block;
                }
                break;
            case WoodlandCleaver when Guardians30(original) >= 3:
                dmg = SeriesDamage30(c, target, c.DynamicVars.Damage.BaseValue * 2, live);
                break;
            case GladeFragrantwoodWard when live:
                dmg = SeriesDamage30(c, target, c.DynamicVars["CalculationBase"].BaseValue +
                    c.DynamicVars.ExtraDamage.BaseValue * HandAfterDraw31(original), true);
                break;
            case ThestaeAnathemaOfDistortion:
                dmg = hits = 0;
                break;
            case AnthuriaToeTappingTorch when c.DynamicVars.Block.IntValue <= 0:
                block = 0;
                break;
            case SetusMaishaBladerights:
                int increase = c.DynamicVars["EnhanceAmount"].IntValue;
                if (live) block = BlockRecalc(c, _ => false, increase);
                else block = Math.Max(0, block) + increase;
                if (!c.IsSuperEvolved) dmg = hits = 0;
                else dmg = SeriesDamage30(c, target, c.DynamicVars.Damage.BaseValue + increase, live);
                break;
            case YuelSocietteDancingDuo:
                if (!c.IsSuperEvolved) dmg = hits = 0;
                else hits = ModHits(original, c.DynamicVars["SuperEvolveHitCount"].IntValue);
                break;
            case AmatazOriginBlader:
                int fairies = CountFairy31(original);
                if (!c.IsSuperEvolved || fairies == 0) dmg = hits = 0;
                else hits = ModHits(original, fairies);
                break;
            case PrimordialColossus when !c.Components.OfType<shadowversebydmod.Scripts.Components.Accelerates.Accelerate>().Any(x => x.IsActive):
                dmg = hits = 0;
                break;
            case MagachiyoBarbedConvict when c.IsSuperEvolved || Combo30(original) >= 8:
                int boost = c.DynamicVars.Strength.IntValue;
                if (live) boost = AppliedPower30<MP.StrengthPower>(c.Owner.Creature, c.Owner.Creature, boost, c);
                dmg = SeriesDamage30(c, target, c.DynamicVars.Damage.BaseValue * 2, live, boost);
                break;
            case BeetleWarrior or RainOfArrows or FrostbornPrincess when Combo30(original) >= 3:
                int mult = c is FrostbornPrincess && Combo30(original) >= 5 ? 3 : 2;
                dmg = SeriesDamage30(c, target, c.DynamicVars.Damage.BaseValue * mult, live);
                break;
            case CupitanIridescentArcher:
                if (!c.IsUpgraded && !Ready(SkyBoundVariable.Key))
                {
                    dmg = hits = 0;
                    break;
                }
                // Each attack goes through ModifyAttackHitCount separately.
                // Two seven-hit attacks with Thumbscrew are 8 + 8, not 15.
                hits = ModHits(original, c.DynamicVars["HitCount"].IntValue) * (Ready(SuperSkyBoundVariable.Key) ? 2 : 1);
                break;
            case SandalphonPrimarchSuccessor:
                hits = ModHits(original, Ready(SuperSkyBoundVariable.Key) ? 5 : 1);
                break;
            case TweyenDarkHuntress:
                int strength = Ready(SkyBoundVariable.Key) ?
                    live ? AppliedPower30<MP.StrengthPower>(c.Owner.Creature, c.Owner.Creature, 1, c) : 1 : 0;
                hits = Ready(SuperSkyBoundVariable.Key) ? 2 : 1;
                dmg = SeriesDamage30(c, target, c.DynamicVars.Damage.BaseValue, live, strength, true);
                break;
            case RinoCleansweepArcher or InoriTimidDragonmaiden:
                if (!Ready(SkyBoundVariable.Key2)) dmg = hits = 0;
                break;
            case MirinSamuraiDreamer:
                var art = ReadArts30(c);
                if (from != null) art = art.Advance();
                hits = ModHits(original, 1 + (art.SkyReady ? 1 : 0) + (art.SuperReady ? 1 : 0));
                break;
            case EahtaGodOfTheBlade or KayaDraconineBrawler:
                hits = ModHits(original, 2);
                break;
            case LuWohLightPersonified:
                hits = ModHits(original, 6);
                break;
            case WilnasFlamePersonified:
                hits = ModHits(original, (c.IsSuperEvolved ? 3 : 2) + (Ready(SkyBoundVariable.Key) ? 1 : 0));
                break;
            case ChaosLegion:
                if (Ready(SkyBoundVariable.Key))
                    dmg = SeriesDamage30(c, target, 2m * c.DynamicVars.Damage.IntValue, live);
                break;
            case MegGirlNextDoor meg:
                if (Ready(SkyBoundVariable.Key) && !c.IsSuperEvolved)
                    dmg = SeriesDamage30(c, target, from == null ? MegBase30(meg) :
                        c.DynamicVars.Damage.BaseValue + (!c.IsUpgraded && c.IsUpgradable ? 10 : 5), live);
                break;
            case IoEnchantingEducator:
                hits = Ready(SkyBoundVariable.Key2) ? 2 : 1;
                break;
            case IllyaQueenOfNight:
                if (!Ready(SkyBoundVariable.Key2)) dmg = hits = 0;
                else
                {
                    hits = ModHits(original, c.IsSuperEvolved ? 2 : 1);
                    if (live && c.Owner.Creature.HasPower<CrimsonPower>())
                        dmg = SeriesDamage30(c, target, c.DynamicVars.Damage.BaseValue, true,
                            AppliedPower30<WamdusStrengthPower>(c.Owner.Creature, c.Owner.Creature, c.DynamicVars.Strength.BaseValue, c));
                }
                break;
            case KarylCattySorceress:
                hits = KarylDraws30(original);
                if (hits == 0) dmg = 0;
                break;
            case ShinobuMausoleumMedium:
                if (Ready(SkyBoundVariable.Key2) && original.IsMutable && original.CombatState != null)
                {
                    int size = Graveyard30(c);
                    dmg = SeriesDamage30(c, target, size, live);
                    hits = 1;
                }
                else dmg = hits = 0;
                break;
            case AkinoNobleHeiress:
                int count = Ready(SkyBoundVariable.Key2) ? AkinoHand30(original) : 0;
                if (count == 0) dmg = hits = 0;
                else hits = ModHits(original, count);
                break;
            case PecorinePeckishPrincess:
                hits = c.IsSuperEvolved ? Food30(original) : 0;
                if (hits == 0) dmg = 0;
                break;
            case SarenOrphanageMatron when !Ready(SkyBoundVariable.Key2):
            case GranAndDjeetaValiantSkyfarers when !c.IsSuperEvolved:
            case LabyristaLabyrinthQueen: // damage comes from her power at end of turn
            case WamdusWaterPersonified: // optional even when super-evolved
                dmg = hits = 0;
                break;
            case AmethDreamEmissary:
                block = 0; // guard or fetch, expose the guard amount separately
                break;
            case SeofonLeaderOfTheEternals seofon:
                block = MathF.Floor(block) * ChangedBySeofon30(seofon, from);
                break;
            case ElderSagebrush:
                hits = ModHits(original, Combo30(original) switch { >= 4 => 3, >= 3 => 2, _ => c.DynamicVars["HitCount"].IntValue });
                break;
            case AmbushFromAbove:
                hits = ModHits(original, Combo30(original) switch { >= 12 => 6, >= 8 => 4, >= 4 => 2, _ => c.DynamicVars["HitCount"].IntValue });
                break;
            case QuietEncouragement:
                hits = Combo30(original) switch { >= 6 => 3, >= 3 => 2, _ => 1 };
                break;
            case SukunaMightyMalleteer:
                int powers = DistinctPowers30(original);
                dmg = SeriesDamage30(c, target, c.DynamicVars["CalculationBase"].BaseValue +
                    c.DynamicVars.ExtraDamage.BaseValue * powers, live);
                break;
            case WildwoodMatriarch when Guardians30(original) >= 3:
                dmg = SeriesDamage30(c, target, c.DynamicVars.Damage.BaseValue * 2, live);
                break;
            case MonkeyOfParadise when Combo30(original) >= 3:
                // OnPlay snapshots the printed base BEFORE the upgrade.
                dmg = SeriesDamage30(c, target, c.DynamicVars.Damage.IntValue + c.DynamicVars["ComboDamage"].IntValue, live);
                break;
            case CometDrive:
                if (UpgradedOthers30(original) is var n && n > 0)
                    dmg = SeriesDamage30(c, target, c.DynamicVars.Damage.BaseValue + n * c.DynamicVars["DamageIncrease"].BaseValue, live);
                break;
            case ManamelSuperCutest:
                dmg = hits = 0;
                if (!c.IsUpgraded) block = 0;
                break;
            case GuardOfTheMachinatree when original.IsMutable && original.CombatState != null:
                if (!DiscardAttackOrPowerReturnHelper.HasCandidate(c.Owner)) block = 0;
                break;
        }
    }
}
